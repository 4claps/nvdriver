//! GPU-bound classes of the RM API and the information controls that need no engine state.
//!
//! Classes: `NV01_DEVICE_0` (0x80, Device), `NV20_SUBDEVICE_0` (0x2080, Subdevice),
//! `NV2081_BINAPI` (0x2081, BinaryApi) and `NV_CONFIDENTIAL_COMPUTE` (0xcb33).
//!
//! Every rule was observed by executing the original (580.178.04) on a GPU object that its
//! own probe and attach routines built for a GV100 (`tools/check_rmapi_binary.py`, record
//! `target/rmapi/original-rmapi-gpu.txt`, replayed without a mask by `rmapi::gpu_tests`).
//! That object is constructed but not initialized: the state stages that follow the attach
//! in the original's first open are not executed there, and they do not exist in this
//! driver. The commands implemented here are the ones whose inputs are fixed by the PCI
//! function, by the registers the attach reads, or by request-time bookkeeping; the table
//! [`UNAVAILABLE`] names what each other workload command is missing.
//!
//! | command | original handler | inputs |
//! |---|---|---|
//! | 0x800280 | `_nv022207rm` -> `_nv031413rm` | GPUs of the device instance |
//! | 0x800289 | `_nv022213rm` | `os_is_grid_supported`, GPU+0xe00, GPU+0x4de6 |
//! | 0x20800119 | `_nv057843rm` | GPU+0x4de3, +0x4de4, +0x4de5, +0x90e, +0x4de2 |
//! | 0x20800131 | `_nv057864rm` | GPU+0x1e2c |
//! | 0x20800145 / 0x20800146 | `_nv057773rm` / `_nv057886rm` | GPU+0x1e2c, GPU+0x1e34 |
//! | 0x20801701 | `_nv058218rm` | GPU+0xd10..+0xd1c (`_nv030823rm` from PMC_BOOT_0), +0xd38 |
//! | 0x20801801 | `_nv057435rm` | GPU+0xcec, +0xcf4, +0xcf8 (`_nv030601rm`) |
//! | 0x2080182b | `_nv057419rm` -> `_nv057420rm` | none on GV100 (`_nv017359rm` is empty) |
//! | 0x20803601 | `_nv057956rm` -> `_nv057957rm` | none without GSP |
//! | 0x20808159 | `_nv057845rm` -> `_nv030743rm` | GPU+0x6d66..+0x6d8e |
//! | 0x20808162 | `_nv057749rm` | GPU+0x541f on GV100 |
//! | 0x20810108 | `_nv017850rm` -> `_nv029325rm` | none on GV100 (no entries) |
//! | 0xcb330101 | `_nv021482rm` | system properties +0xa4..+0xa8, GPU manager capabilities |
//!
//! Slice 3b adds the commands whose state the original's constructors and the start of its
//! PreInit pass build; the producers are in `rmapi::providers`:
//!
//! | command | original handler | producer |
//! |---|---|---|
//! | 0x800292 | `_nv022202rm` -> `_nv030463rm` | `providers::class_db` |
//! | 0x801402 | `_nv022229rm` -> `_nv013913rm` -> `_nv039407rm` | `providers::kernel_bus` |
//! | 0x2080182a | `_nv057446rm` -> `_nv057447rm` | `providers::bif` |
//! | 0x2080220c / 0x20802210 | `_nv058617rm` / `_nv058619rm` -> `_nv042163rm` | `providers::kernel_rc` |
//!
//! Slice 3c adds the engine list, whose state the copy-engine stage bodies of the first
//! open produce (`providers::kernel_ce`), and slice 4 the address-space objects
//! (`rmapi::vaspace`):
//!
//! | command or class | original | producer |
//! |---|---|---|
//! | 0x20800170 | `_nv057800rm` -> `_nv031235rm` | `providers::kernel_ce` |
//! | 0x90f1, 0x801806 | `_nv059869rm`, `_nv022155rm` | `vaspace::construct`, `vaspace::va_caps` |
//! | 0x503c, 0x503c0102, 0x503c0103 | `_nv059452rm`, `_nv059454rm`, `_nv059457rm` | `vaspace::P2p` |
//!
//! Slice 6 adds the channel classes and their controls (`rmapi::channel`, hardware effects
//! behind `channel::Engine`) and the event class (`rmapi::event`).
use super::mem_mapper::{MemMapperNode, ObjectIdentities, MM_OBJ_ID_MISSING};
use crate::gpu::{
    chip_arch::{ArchFamily, MmuFormat},
    cpu_rm_info,
};
use crate::mmu::ramin::Aperture;
use crate::resources::ResourceDescriptor;
use crate::rmapi::channel::{self, Engine, MemoryInfo, PageDir, Resolver, SpaceInfo};
use crate::rmapi::control_table::ControlMethod;
use crate::rmapi::ctrl_ext;
use crate::rmapi::ctrl_ext10;
use crate::rmapi::ctrl_ext2;
use crate::rmapi::ctrl_ext3;
use crate::rmapi::ctrl_ext4;
use crate::rmapi::ctrl_ext5;
use crate::rmapi::ctrl_ext6;
use crate::rmapi::ctrl_ext7;
use crate::rmapi::ctrl_ext8;
use crate::rmapi::ctrl_ext9;
use crate::rmapi::event;
use crate::rmapi::memory::{self, Backing, OsMemory, VideoRegion};
use crate::rmapi::providers::bif::{self, Atomics};
use crate::rmapi::providers::class_db::{self, DisplayFuse, Stage};
use crate::rmapi::providers::kernel_bus::{self, Chipset};
use crate::rmapi::providers::kernel_ce::{self, CeMapping};
use crate::rmapi::providers::kernel_rc::{self, Requests, Watchdog};
use crate::rmapi::rusd;
use crate::rmapi::server::{ObjectRef, Objects, Scope};
use crate::rmapi::slab::{DefaultAlloc, DynVec, HandleIndex, RmAlloc, Slab};
use crate::rmapi::status;
use crate::rmapi::system::GpuTable;
use crate::rmapi::vaspace::{self, Constructed, P2p, VaSpace};
use nv_rs_abi::NvStatus;
#[cfg(test)]
extern crate std;

pub const CLASS_DEVICE: u32 = 0x80;
pub const CLASS_SUBDEVICE: u32 = 0x2080;
pub const CLASS_BINARY_API: u32 = 0x2081;
pub const CLASS_P2P: u32 = 0x503b;
pub const CLASS_DEBUGGER: u32 = 0x83de;
pub const CLASS_DEBUGGER_V2: u32 = 0x83df;
pub const CLASS_GF100_PROFILER: u32 = 0x90cc;
pub const CLASS_MAXWELL_PROFILER: u32 = 0xb0cc;
pub const CLASS_MAXWELL_PROFILER_CONTEXT: u32 = 0xb1cc;
pub const CLASS_MAXWELL_PROFILER_DEVICE: u32 = 0xb2cc;
pub const CLASS_ACCESS_COUNTER_NOTIFY_BUFFER: u32 = 0xc365;
pub const CLASS_MAXWELL_SEC2: u32 = 0xb6b9;
pub const CLASS_NVENC_SW_SESSION: u32 = 0xa0bc;
pub const CLASS_NVFBC_SW_SESSION: u32 = 0xa0bd;
pub const CLASS_GF100_TIMED_SEMAPHORE_SW: u32 = 0x9074;
pub const CLASS_SUBDEVICE_DIAG: u32 = 0x208f;
pub const CLASS_NV40_I2C: u32 = 0x402c;
pub const CLASS_GF100_DISP_SF_USER: u32 = 0x9072;
pub const CLASS_GF100_ZBC_CLEAR: u32 = 0x9096;
pub const CLASS_MEMORY_MAPPER: u32 = 0x00fe;
pub const CLASS_AMPERE_SMC_PARTITION_REF: u32 = 0xc637;
pub const CLASS_AMPERE_SMC_EXEC_PARTITION_REF: u32 = 0xc638;
pub const CLASS_AMPERE_SMC_CONFIG_SESSION: u32 = 0xc639;
pub const CLASS_AMPERE_SMC_MONITOR_SESSION: u32 = 0xc640;
pub const CLASS_KEPLER_DEVICE_VGPU: u32 = 0xa080;
pub const CLASS_HOST_VGPU_DEVICE: u32 = 0xa082;
pub const CLASS_GRID_DISPLAYLESS: u32 = 0xa083;
pub const CLASS_HOST_VGPU_DEVICE_KERNEL: u32 = 0xa084;
pub const CLASS_AMP_OFA: u32 = 0xc6fa;
pub const CLASS_ADA_OFA: u32 = 0xc7fa;
pub const CLASS_HOPPER_OFA: u32 = 0xc9fa;
pub const CLASS_AMP_NVJPG: u32 = 0xc4d1;
pub const CLASS_HOPPER_NVJPG: u32 = 0xc9d1;
pub const CLASS_MEMORY_MULTICAST_FABRIC: u32 = 0x00fd;
pub const CLASS_SEMAPHORE_SURFACE: u32 = 0x00da;
pub const CLASS_CONFIDENTIAL_COMPUTE: u32 = 0xcb33;
pub const CLASS_MPS_COMPUTE: u32 = 0x900e;
pub const CMD_DEBUG_SET_EXCEPTION_MASK: u32 = 0x83de_0309;
pub const CMD_DEBUG_READ_ALL_SM_ERROR_STATES: u32 = 0x83de_030c;

pub const CMD_NUM_SUBDEVICES: u32 = 0x80_0280;
pub const CMD_GPU_GET_SUBDEVICE_MASKS: u32 = 0x80_0281;
pub const CMD_GPU_SET_DISPLAY_OWNER: u32 = 0x80_0282;
pub const CMD_GPU_GET_DISPLAY_OWNER: u32 = 0x80_0283;
pub const CMD_GPU_SET_VIDLINK: u32 = 0x80_0285;
pub const CMD_VIRTUALIZATION_MODE: u32 = 0x80_0289;
pub const CMD_GPU_GET_BYTE_541D: u32 = 0x80_028e;
pub const CMD_GPU_SYNC_DISPLAY_OWNER: u32 = 0x80_0290;
pub const CMD_GPU_GET_BYTE_96A: u32 = 0x80_0298;
pub const CMD_SIMULATION_INFO: u32 = 0x2080_0119;
pub const CMD_SET_COMPUTE_MODE_RULES: u32 = 0x2080_0130;
pub const CMD_QUERY_COMPUTE_MODE_RULES: u32 = 0x2080_0131;
pub const CMD_GPU_QUERY_GCX_PRESENT: u32 = 0x2080_013c;
pub const CMD_GPU_SET_FB_422: u32 = 0x2080_014c;
pub const CMD_ACQUIRE_COMPUTE_MODE_RESERVATION: u32 = 0x2080_0145;
pub const CMD_RELEASE_COMPUTE_MODE_RESERVATION: u32 = 0x2080_0146;
pub const CMD_ARCH_INFO: u32 = 0x2080_1701;
pub const CMD_MC_SERVICE_INTERRUPTS: u32 = 0x2080_1702;
pub const CMD_CLK_GET_DOMAINS: u32 = 0x2080_9001;
pub const CMD_CLK_GET_INFO_V2: u32 = 0x2080_9004;
pub const CMD_CLK_GET_PUBLIC_DOMAINS: u32 = 0x2080_9009;
pub const CMD_CLK_GET_PUBLIC_DOMAIN_INFO: u32 = 0x2080_9064;
pub const CMD_PERF_GET_PSTATES_INFO: u32 = 0x2080_a001;
pub const CMD_PERF_GET_ACTIVE_CLOCKING: u32 = 0x2080_a005;
pub const CMD_PERF_SET_ACTIVE_CLOCKING: u32 = 0x2080_a006;
pub const CMD_PERF_GET_CURRENT_PSTATE_INDEX: u32 = 0x2080_a009;
pub const CMD_PERF_SET_AUX_POWER_STATE: u32 = 0x2080_a00e;
pub const CMD_PERF_GET_AUX_POWER_STATE: u32 = 0x2080_a00f;
pub const CMD_PERF_GET_POWERSTATE_CAPS: u32 = 0x2080_a020;
pub const CMD_PERF_GET_VIRTUAL_PSTATE_INFO: u32 = 0x2080_a026;
pub const CMD_PERF_GET_CAPS: u32 = 0x2080_a084;
pub const CMD_PERF_GET_CURRENT_PSTATE: u32 = 0x2080_2068;
pub const CMD_PERF_GET_UTILIZATION: u32 = 0x2080_2069;
pub const CMD_PERF_GET_PERF_DECREASE_INFO: u32 = 0x2080_206e;
pub const CMD_MC_GET_MANUFACTURER: u32 = 0x2080_1703;
pub const CMD_PCI_INFO: u32 = 0x2080_1801;
/// `NV2080_CTRL_CMD_BUS_GET_PCI_INFO_V2` (28 bytes), added after 580.178.04 (580.196.07 NVML
/// asks for it when it reports `pci.bus_id`).
pub const CMD_PCI_INFO_V2: u32 = 0x2080_183c;
pub const CMD_C2C_INFO: u32 = 0x2080_182b;
pub const CMD_GSP_FEATURES: u32 = 0x2080_3601;
pub const CMD_BYTE_TABLE: u32 = 0x2080_8159;
pub const CMD_PREDICATE: u32 = 0x2080_8162;
pub const CMD_GPU_ACQUIRE_RESOURCE_LOCK: u32 = 0x2080_8163;
pub const CMD_GPU_RELEASE_RESOURCE_LOCK: u32 = 0x2080_8164;
pub const CMD_GPU_GET_BYTE_6D65: u32 = 0x2080_8165;
pub const CMD_GPU_GET_VIRT_BAREMETAL_MODE: u32 = 0x2080_81ea;
pub const CMD_GPU_NOOP_0167: u32 = 0x2080_0167;
pub const CMD_GPU_QUERY_STATE_01B2: u32 = 0x2080_01b2;
pub const CMD_GPU_UNSUPPORTED_01E4: u32 = 0x2080_01e4;
pub const CMD_BUS_GET_BIF_CHIPSET_FLAGS: u32 = 0x2080_1817;
pub const CMD_NVLINK_SET_MIG_FABRIC: u32 = 0x2080_3086;
pub const CMD_NVLINK_GET_BYTE_1660: u32 = 0x2080_3087;
pub const CMD_PERF_GET_BYTE_88221: u32 = 0x2080_a02a;
pub const CMD_PERF_GET_BYTE_88222: u32 = 0x2080_a02b;
pub const CMD_PERF_GET_BYTE_353: u32 = 0x2080_a02f;
pub const CMD_PERF_GET_FLAG_337: u32 = 0x2080_a030;
pub const CMD_PERF_SET_BYTE_88223: u32 = 0x2080_a03a;
pub const CMD_PERF_GET_BYTE_8DA2C: u32 = 0x2080_a06c;
pub const CMD_CLK_SET_PUBLIC_DOMAIN_65: u32 = 0x2080_9065;
pub const CMD_RC_GET_CLEAN_ERROR_HISTORY: u32 = 0x2080_2212;
pub const CMD_NVLINK_SET_BYTE_30678: u32 = 0x2080_3092;
pub const CMD_CLK_GET_FLAG_7F6: u32 = 0x2080_9038;
pub const CMD_CLK_SET_FLAG_7F6: u32 = 0x2080_9039;
pub const CMD_PERF_SET_FLAG_340: u32 = 0x2080_a053;
pub const CMD_PERF_GET_FLAG_33B: u32 = 0x2080_a054;
pub const CMD_PERF_GET_COUNTERS_88210: u32 = 0x2080_a05e;
pub const CMD_PERF_GET_WORD_1B70: u32 = 0x2080_a063;
pub const CMD_PERF_GET_BYTE_378: u32 = 0x2080_a06e;
pub const CMD_PERF_GET_FLAG_378: u32 = 0x2080_a06f;
pub const CMD_PERF_SET_FLAG_881F0: u32 = 0x2080_a074;
pub const CMD_PERF_SET_BYTE_8F208: u32 = 0x2080_a085;
pub const CMD_PERF_QUERY_357: u32 = 0x2080_a08c;
pub const CMD_PERF_SET_FLAG_337: u32 = 0x2080_a031;
pub const CMD_NVLINK_GET_BYTE_30540: u32 = 0x2080_3041;
pub const CMD_PERF_SET_357: u32 = 0x2080_a08d;
pub const CMD_PERF_GET_357_BYTE: u32 = 0x2080_a08e;
pub const CMD_PERF_GET_WORDS_1B98: u32 = 0x2080_a0a0;
pub const CMD_PERF_NOOP_A0BA: u32 = 0x2080_a0ba;
pub const CMD_PERF_GET_CLK_BYTE_179: u32 = 0x2080_a0bb;
pub const CMD_PERF_GET_BYTE_88226: u32 = 0x2080_a0f4;
pub const CMD_VGPU_UNSUPPORTED_4002: u32 = 0x2080_4002;
pub const CMD_VGPU_UNSUPPORTED_4008: u32 = 0x2080_4008;
pub const CMD_BINARY_API_108: u32 = 0x2081_0108;
pub const CMD_CC_CAPABILITIES: u32 = 0xcb33_0101;
pub const CMD_CLASS_LIST: u32 = 0x80_0292;
pub const CMD_HOST_CAPS: u32 = 0x80_1402;
pub const CMD_PCIE_GPU_ATOMICS: u32 = 0x2080_182a;
pub const CMD_RC_GET_WATCHDOG_INFO: u32 = 0x2080_2209;
pub const CMD_RC_GET_WATCHDOG_TIMEOUT: u32 = 0x2080_2205;
pub const CMD_RC_RESET_COUNTER: u32 = 0x2080_2207;
pub const CMD_RC_DISABLE_WATCHDOG: u32 = 0x2080_220a;
pub const CMD_RC_ENABLE_WATCHDOG: u32 = 0x2080_220b;
pub const CMD_GPU_GET_SUBDEVICE_MASK: u32 = 0x2080_0118;
pub const CMD_GPU_GET_COMPUTE_MODE_RESERVATION_STATE: u32 = 0x2080_0128;
pub const CMD_GPU_GET_FERMI_GPC_INFO: u32 = 0x2080_0137;
pub const CMD_GPU_GET_FERMI_TPC_INFO: u32 = 0x2080_0138;
pub const CMD_GPU_GET_FERMI_ZCULL_INFO: u32 = 0x2080_0139;
pub const CMD_GPU_GET_ID: u32 = 0x2080_0142;
pub const CMD_GPU_SET_COMPUTE_PROHIBITED: u32 = 0x2080_0143;
pub const CMD_GPU_GET_COMPUTE_PROHIBITED: u32 = 0x2080_0144;
pub const CMD_GPU_MODIFY_SW_STATE_PERSISTENCE: u32 = 0x80_0287;
pub const CMD_GPU_QUERY_SW_STATE_PERSISTENCE: u32 = 0x80_0288;
pub const CMD_ECC_GET_CLIENT_EXPOSED_COUNTERS_INFO: u32 = 0x2080_3404;
pub const CMD_RC_RELEASE_WATCHDOG_REQUESTS: u32 = 0x2080_220c;
pub const CMD_RC_SOFT_DISABLE_WATCHDOG: u32 = 0x2080_2210;
pub const CMD_RC_SET_CLEAN_ERROR_HISTORY: u32 = 0x2080_2211;
pub const CMD_ENGINES: u32 = 0x2080_0170;
pub const CMD_FB_CAPS_V2: u32 = 0x80_1307;
pub const CMD_FB_SET_ZBC_REFERENCED: u32 = 0x80_1308;
pub const CMD_PERF_SET_CUDA_LIMIT: u32 = 0x80_1909;
pub const CMD_GPU_INFO_V2: u32 = 0x2080_0102;
pub const CMD_GPU_NAME_STRING: u32 = 0x2080_0110;
pub const CMD_GPU_SHORT_NAME_STRING: u32 = 0x2080_0111;
pub const CMD_GPU_ECC_STATUS: u32 = 0x2080_012f;
pub const CMD_GPU_GID_INFO: u32 = 0x2080_014a;
pub const CMD_GPU_SET_MIG_MODE: u32 = 0x2080_0183;
pub const CMD_GPU_GET_FABRIC_STATE: u32 = 0x2080_0189;
pub const CMD_GPU_SET_VGPU_BAR1_P2P: u32 = 0x2080_0190;
pub const CMD_GPU_SET_VGPU_BAR1_MODE: u32 = 0x2080_0192;
pub const CMD_GPU_COMPUTE_POLICY: u32 = 0x2080_0195;
pub const CMD_GR_INFO: u32 = 0x2080_1201;
pub const CMD_GR_SET_CTXSW_PREEMPTION_MODE: u32 = 0x2080_1210;
pub const CMD_GR_GLOBAL_SM_ORDER: u32 = 0x2080_121b;
pub const CMD_GR_CAPS_V2: u32 = 0x2080_1227;
pub const CMD_GR_GPC_MASK: u32 = 0x2080_122a;
pub const CMD_GR_TPC_MASK: u32 = 0x2080_122b;
pub const CMD_GR_ZCULL_MASK: u32 = 0x2080_1234;
pub const CMD_GR_PES_MASK: u32 = 0x2080_1237;
pub const CMD_FB_INFO_V1: u32 = 0x2080_1301;
pub const CMD_FB_INFO_V2: u32 = 0x2080_1303;
pub const CMD_FB_GET_GPU_CACHE_INFO: u32 = 0x2080_1315;
pub const CMD_FB_SET_MEMSYS_8C49: u32 = 0x2080_1341;
pub const CMD_MC_QUERY_POWERGATING_PARAMETER: u32 = 0x2080_1706;
pub const CMD_MC_SET_POWERGATING_PARAMETER: u32 = 0x2080_1707;
pub const CMD_MC_SET_GMMU_200: u32 = 0x2080_170c;
pub const CMD_PCI_BAR_INFO: u32 = 0x2080_1803;
pub const CMD_BUS_INFO: u32 = 0x2080_1802;
pub const CMD_BUS_INFO_V2: u32 = 0x2080_1823;
pub const CMD_BIOS_INFO: u32 = 0x2080_0802;
/// `NV2080_CTRL_BIOS_INFO_MAX_SIZE` (580.178.04 & 620.73.04 `ctrl2080bios.h:42`).
pub const BIOS_INFO_MAX_SIZE: usize = 0x0f;
/// `NV2080_CTRL_BUS_INFO_MAX_LIST_SIZE` (580.178.04 `ctrl2080bus.h:341`, 620.73.04 `:390`).
pub const BUS_INFO_MAX_LIST_SIZE: usize = 0x34;
/// `NV2080_CTRL_FB_INFO_MAX_LIST_SIZE` (580.178.04 `ctrl2080fb.h:372`, 620.73.04 `:397`).
pub const FB_INFO_MAX_LIST_SIZE: usize = 0x80;
pub const CMD_GPU_QUERY_ECC_CONFIGURATION: u32 = 0x2080_0133;
pub const CMD_GPU_GET_OEM_BOARD_INFO: u32 = 0x2080_013f;
pub const CMD_GPU_GET_INFOROM_OBJECT_VERSION: u32 = 0x2080_014b;
pub const CMD_GPU_GET_INFOROM_IMAGE_VERSION: u32 = 0x2080_0156;
pub const CMD_GPU_VALIDATE_INFOROM: u32 = 0x2080_0157;
pub const CMD_GPU_GET_FABRIC_PROBE_STATE: u32 = 0x2080_01a3;
pub const CMD_GPU_GET_PART_NUMBER: u32 = 0x2080_01a4;
pub const CMD_FB_GET_OFFLINED_PAGES: u32 = 0x2080_1322;
pub const CMD_NVLINK_GET_PLATFORM_INFO: u32 = 0x2080_3083;
pub const CMD_THERMAL_POLICY_GET_INFO: u32 = 0x2080_852a;
pub const CMD_THERMAL_POLICY_GET_CONTROL: u32 = 0x2080_852c;
pub const CMD_THERMAL_DEVICE_GET_INFO: u32 = 0x2080_8536;
pub const CMD_THERMAL_CHANNEL_GET_INFO: u32 = 0x2080_853a;
pub const CMD_THERMAL_CHANNEL_GET_STATUS: u32 = 0x2080_853b;
pub const CMD_THERMAL_EVENT_STATS: u32 = 0x2080_8542;
pub const CMD_THERMAL_EVENT_TEMP: u32 = 0x2080_8546;
pub const CMD_CLK_DOMAINS_GET_INFO: u32 = 0x2080_9019;
pub const CMD_PERF_GET_PERF_DECREASE_INFO_A014: u32 = 0x2080_a014;
pub const CMD_PERF_GET_PSTATES20_BOOST: u32 = 0x2080_a060;
pub const CMD_PERF_GET_CLOCKS_THROTTLE_REASONS_COUNTERS: u32 = 0x2080_a081;
pub const CMD_PERF_VPSTATES_GET_INFO: u32 = 0x2080_a0a4;
pub const CMD_PERF_VPSTATES_GET_CONTROL: u32 = 0x2080_a0a6;
pub const CMD_PERF_PSTATES_GET_INFO: u32 = 0x2080_a0a7;
pub const CMD_PERF_PSTATES_GET_STATUS: u32 = 0x2080_a0a8;
pub const CMD_PMGR_PWR_MONITOR_GET_INFO: u32 = 0x2080_a612;
pub const CMD_PMGR_PWR_MONITOR_GET_STATUS: u32 = 0x2080_a613;
pub const CMD_PMGR_PWR_POLICY_GET_INFO: u32 = 0x2080_a618;
pub const CMD_PMGR_PWR_POLICY_GET_CONTROL: u32 = 0x2080_a61a;
pub const CMD_PMGR_PWR_POLICY_IDX_LIMIT_ARB_INPUT_GET_CLIENT: u32 = 0x2080_a61d;
pub const CMD_PMGR_PWR_POLICY_IDX_LIMIT_ARB_INPUT_GET: u32 = 0x2080_a61f;
pub const CMD_PMGR_PWR_POLICY_IDX_LIMIT_ARB_INPUT_SET: u32 = 0x2080_e61e;
pub const CMD_PERF_LIMITS_SET_STATUS_V2: u32 = ctrl_ext4::CMD_PERF_E0_E0AF;
pub const CMD_ECC_GET_AGGREGATE_ERROR_COUNTS: u32 = 0x2080_b400;
pub const CMD_ECC_GET_DETAILED_ERROR_COUNTS: u32 = 0x2080_b402;
pub const CMD_INFOROM_BBX_GET_FLUSH_INFO: u32 = 0x90e7_0113;
pub const CMD_GR_ECC_GET_ERRORS: u32 = 0xc3e0_0101;
pub const CMD_FB_ECC_GET_ERRORS: u32 = 0xc3e1_0101;
pub const CMD_BUS_SET_KBIF_PCIE_GEN: u32 = 0x2080_182c;
pub const CMD_PERF_BOOST: u32 = 0x2080_200a;
pub const CMD_CE_ALL_CAPS: u32 = 0x2080_2a0a;
pub const CMD_TIMER_GET_GPU_CPU_TIME_CORRELATION_INFO: u32 = 0x2080_0406;
pub const CMD_GPU_GET_ENCODER_STATS: u32 = 0x2080_016d;
pub const CMD_GPU_GET_FBC_STATS: u32 = 0x2080_017b;
pub const CMD_THERMAL_SYSTEM_EXECUTE_V2: u32 = 0x2080_0513;
pub const CMD_BUS_GET_PCIE_ERROR_COUNTERS: u32 = 0x2080_1813;
pub const CMD_BUS_GET_PCIE_THROUGHPUT: u32 = 0x2080_1819;
pub const CMD_PERF_GET_ENGINE_UTILIZATION: u32 = 0x2080_2087;
pub const CMD_PERF_GET_CURRENT_CLOCKS_THROTTLE_REASONS: u32 = 0x2080_a080;
pub const CMD_PERF_GET_UTILIZATION_V2: u32 = 0x2080_a097;
pub const CMD_NVLINK_CAPS: u32 = 0x2080_3001;
pub const CMD_NVLINK_STATUS: u32 = 0x2080_3002;
pub const CMD_NVLINK_SET_LINK_POWER: u32 = 0x2080_300c;
pub const CMD_NVLINK_GET_LINK_POWER: u32 = 0x2080_300e;
pub const CMD_NVLINK_SET_POWER_STATE: u32 = 0x2080_3023;
pub const CMD_NVLINK_SYNC_LINKS: u32 = 0x2080_303a;
pub const CMD_GRMGR_FS_INFO: u32 = 0x2080_3801;

/// Commands on GPU-bound objects that have a body here.
pub const IMPLEMENTED: [u32; 2077] = [
    CMD_DEBUG_SET_EXCEPTION_MASK,
    CMD_DEBUG_READ_ALL_SM_ERROR_STATES,
    CMD_NUM_SUBDEVICES,
    CMD_GPU_GET_SUBDEVICE_MASKS,
    CMD_GPU_SET_DISPLAY_OWNER,
    CMD_GPU_GET_DISPLAY_OWNER,
    CMD_GPU_SET_VIDLINK,
    CMD_VIRTUALIZATION_MODE,
    CMD_GPU_GET_BYTE_541D,
    CMD_GPU_SYNC_DISPLAY_OWNER,
    CMD_GPU_GET_BYTE_96A,
    CMD_FB_SET_ZBC_REFERENCED,
    CMD_FB_SET_MEMSYS_8C49,
    CMD_MC_QUERY_POWERGATING_PARAMETER,
    CMD_MC_SET_POWERGATING_PARAMETER,
    CMD_MC_SET_GMMU_200,
    CMD_BUS_SET_KBIF_PCIE_GEN,
    CMD_SIMULATION_INFO,
    CMD_SET_COMPUTE_MODE_RULES,
    CMD_QUERY_COMPUTE_MODE_RULES,
    CMD_GPU_QUERY_GCX_PRESENT,
    CMD_GPU_SET_FB_422,
    CMD_GPU_GET_FERMI_GPC_INFO,
    CMD_GPU_GET_FERMI_TPC_INFO,
    CMD_GPU_GET_FERMI_ZCULL_INFO,
    CMD_GPU_SET_COMPUTE_PROHIBITED,
    CMD_GPU_GET_COMPUTE_PROHIBITED,
    CMD_ACQUIRE_COMPUTE_MODE_RESERVATION,
    CMD_RELEASE_COMPUTE_MODE_RESERVATION,
    CMD_ARCH_INFO,
    CMD_MC_SERVICE_INTERRUPTS,
    CMD_CLK_GET_DOMAINS,
    CMD_CLK_GET_INFO_V2,
    CMD_CLK_GET_PUBLIC_DOMAINS,
    CMD_CLK_GET_PUBLIC_DOMAIN_INFO,
    CMD_PERF_GET_PSTATES_INFO,
    CMD_PERF_GET_ACTIVE_CLOCKING,
    CMD_PERF_SET_ACTIVE_CLOCKING,
    CMD_PERF_GET_CURRENT_PSTATE_INDEX,
    CMD_PERF_SET_AUX_POWER_STATE,
    CMD_PERF_GET_AUX_POWER_STATE,
    CMD_PERF_GET_POWERSTATE_CAPS,
    CMD_PERF_GET_VIRTUAL_PSTATE_INFO,
    CMD_PERF_GET_CAPS,
    CMD_PERF_GET_CURRENT_PSTATE,
    CMD_PERF_GET_UTILIZATION,
    CMD_PERF_GET_PERF_DECREASE_INFO,
    CMD_MC_GET_MANUFACTURER,
    CMD_PCI_INFO,
    CMD_C2C_INFO,
    CMD_GSP_FEATURES,
    CMD_BYTE_TABLE,
    CMD_PREDICATE,
    CMD_GPU_ACQUIRE_RESOURCE_LOCK,
    CMD_GPU_RELEASE_RESOURCE_LOCK,
    CMD_GPU_GET_BYTE_6D65,
    CMD_GPU_GET_VIRT_BAREMETAL_MODE,
    CMD_GPU_NOOP_0167,
    CMD_GPU_QUERY_STATE_01B2,
    CMD_GPU_UNSUPPORTED_01E4,
    CMD_BUS_GET_BIF_CHIPSET_FLAGS,
    CMD_NVLINK_SET_MIG_FABRIC,
    CMD_NVLINK_GET_BYTE_1660,
    CMD_PERF_GET_BYTE_88221,
    CMD_PERF_GET_BYTE_88222,
    CMD_PERF_GET_BYTE_353,
    CMD_PERF_GET_FLAG_337,
    CMD_PERF_SET_BYTE_88223,
    CMD_PERF_GET_BYTE_8DA2C,
    CMD_CLK_SET_PUBLIC_DOMAIN_65,
    CMD_RC_GET_CLEAN_ERROR_HISTORY,
    CMD_NVLINK_SET_BYTE_30678,
    CMD_CLK_GET_FLAG_7F6,
    CMD_CLK_SET_FLAG_7F6,
    CMD_PERF_SET_FLAG_340,
    CMD_PERF_GET_FLAG_33B,
    CMD_PERF_GET_COUNTERS_88210,
    CMD_PERF_GET_WORD_1B70,
    CMD_PERF_GET_BYTE_378,
    CMD_PERF_GET_FLAG_378,
    CMD_PERF_SET_FLAG_881F0,
    CMD_PERF_SET_BYTE_8F208,
    CMD_PERF_QUERY_357,
    CMD_PERF_SET_FLAG_337,
    CMD_NVLINK_GET_BYTE_30540,
    CMD_PERF_SET_357,
    CMD_PERF_GET_357_BYTE,
    CMD_PERF_GET_WORDS_1B98,
    CMD_PERF_NOOP_A0BA,
    CMD_PERF_GET_CLK_BYTE_179,
    CMD_PERF_GET_BYTE_88226,
    CMD_VGPU_UNSUPPORTED_4002,
    CMD_VGPU_UNSUPPORTED_4008,
    CMD_BINARY_API_108,
    CMD_CC_CAPABILITIES,
    CMD_CLASS_LIST,
    CMD_HOST_CAPS,
    CMD_PCIE_GPU_ATOMICS,
    CMD_RC_GET_WATCHDOG_INFO,
    CMD_RC_GET_WATCHDOG_TIMEOUT,
    CMD_RC_RESET_COUNTER,
    CMD_RC_DISABLE_WATCHDOG,
    CMD_RC_ENABLE_WATCHDOG,
    CMD_GPU_GET_SUBDEVICE_MASK,
    CMD_GPU_GET_COMPUTE_MODE_RESERVATION_STATE,
    CMD_GPU_GET_ID,
    CMD_GPU_MODIFY_SW_STATE_PERSISTENCE,
    CMD_GPU_QUERY_SW_STATE_PERSISTENCE,
    CMD_ECC_GET_CLIENT_EXPOSED_COUNTERS_INFO,
    CMD_RC_RELEASE_WATCHDOG_REQUESTS,
    CMD_RC_SOFT_DISABLE_WATCHDOG,
    CMD_RC_SET_CLEAN_ERROR_HISTORY,
    CMD_ENGINES,
    CMD_FB_CAPS_V2,
    CMD_PERF_SET_CUDA_LIMIT,
    CMD_GPU_INFO_V2,
    CMD_GPU_NAME_STRING,
    CMD_GPU_SHORT_NAME_STRING,
    CMD_GPU_ECC_STATUS,
    CMD_GPU_GID_INFO,
    CMD_GPU_SET_MIG_MODE,
    CMD_GPU_GET_FABRIC_STATE,
    CMD_GPU_SET_VGPU_BAR1_P2P,
    CMD_GPU_SET_VGPU_BAR1_MODE,
    CMD_GPU_COMPUTE_POLICY,
    CMD_GR_INFO,
    CMD_GR_SET_CTXSW_PREEMPTION_MODE,
    CMD_GR_GLOBAL_SM_ORDER,
    CMD_GR_CAPS_V2,
    CMD_GR_GPC_MASK,
    CMD_GR_TPC_MASK,
    CMD_GR_ZCULL_MASK,
    CMD_GR_PES_MASK,
    CMD_FB_INFO_V2,
    CMD_FB_GET_GPU_CACHE_INFO,
    CMD_PCI_BAR_INFO,
    CMD_BUS_INFO_V2,
    CMD_GPU_QUERY_ECC_CONFIGURATION,
    CMD_GPU_GET_OEM_BOARD_INFO,
    CMD_GPU_GET_INFOROM_OBJECT_VERSION,
    CMD_GPU_GET_INFOROM_IMAGE_VERSION,
    CMD_GPU_VALIDATE_INFOROM,
    crate::rmapi::pid_info::CMD_GET_PIDS,
    CMD_GPU_GET_FABRIC_PROBE_STATE,
    CMD_GPU_GET_PART_NUMBER,
    CMD_FB_GET_OFFLINED_PAGES,
    CMD_NVLINK_GET_PLATFORM_INFO,
    CMD_THERMAL_POLICY_GET_INFO,
    CMD_THERMAL_POLICY_GET_CONTROL,
    CMD_THERMAL_DEVICE_GET_INFO,
    CMD_THERMAL_CHANNEL_GET_INFO,
    CMD_THERMAL_CHANNEL_GET_STATUS,
    CMD_THERMAL_EVENT_STATS,
    CMD_THERMAL_EVENT_TEMP,
    CMD_CLK_DOMAINS_GET_INFO,
    CMD_PERF_GET_PERF_DECREASE_INFO_A014,
    CMD_PERF_GET_PSTATES20_BOOST,
    CMD_PERF_GET_CLOCKS_THROTTLE_REASONS_COUNTERS,
    CMD_PERF_VPSTATES_GET_INFO,
    CMD_PERF_VPSTATES_GET_CONTROL,
    CMD_PERF_PSTATES_GET_INFO,
    CMD_PERF_PSTATES_GET_STATUS,
    CMD_PMGR_PWR_MONITOR_GET_INFO,
    CMD_PMGR_PWR_MONITOR_GET_STATUS,
    CMD_PMGR_PWR_POLICY_GET_INFO,
    CMD_PMGR_PWR_POLICY_GET_CONTROL,
    CMD_PMGR_PWR_POLICY_IDX_LIMIT_ARB_INPUT_GET_CLIENT,
    CMD_PMGR_PWR_POLICY_IDX_LIMIT_ARB_INPUT_GET,
    CMD_ECC_GET_AGGREGATE_ERROR_COUNTS,
    CMD_ECC_GET_DETAILED_ERROR_COUNTS,
    CMD_INFOROM_BBX_GET_FLUSH_INFO,
    CMD_GR_ECC_GET_ERRORS,
    CMD_FB_ECC_GET_ERRORS,
    CMD_PERF_BOOST,
    CMD_CE_ALL_CAPS,
    CMD_TIMER_GET_GPU_CPU_TIME_CORRELATION_INFO,
    CMD_GPU_GET_ENCODER_STATS,
    CMD_GPU_GET_FBC_STATS,
    CMD_THERMAL_SYSTEM_EXECUTE_V2,
    CMD_BUS_GET_PCIE_ERROR_COUNTERS,
    CMD_BUS_GET_PCIE_THROUGHPUT,
    CMD_PERF_GET_ENGINE_UTILIZATION,
    CMD_PERF_GET_CURRENT_CLOCKS_THROTTLE_REASONS,
    CMD_PERF_GET_UTILIZATION_V2,
    CMD_NVLINK_CAPS,
    CMD_NVLINK_STATUS,
    CMD_NVLINK_SET_LINK_POWER,
    CMD_NVLINK_GET_LINK_POWER,
    CMD_NVLINK_SET_POWER_STATE,
    CMD_NVLINK_SYNC_LINKS,
    CMD_GRMGR_FS_INFO,
    vaspace::CMD_VA_CAPS,
    vaspace::CMD_P2P_REGISTER_VA_SPACE,
    vaspace::CMD_P2P_UNREGISTER_VA_SPACE,
    memory::CMD_ADDR_SPACE_TYPE,
    memory::CMD_P2P_REGISTER_VIDMEM,
    memory::CMD_P2P_UNREGISTER_VIDMEM,
    channel::CMD_SCHEDULE,
    channel::CMD_SET_TIMESLICE,
    channel::CMD_PREEMPT,
    channel::CMD_CHANNEL_LIST,
    channel::CMD_CLASS_ENGINE_ID,
    channel::CMD_WORK_SUBMIT_TOKEN,
    channel::CMD_CTX_BUFFER_SIZE,
    channel::CMD_PROMOTE_CTX,
    channel::CMD_EVICT_CTX,
    ctrl_ext::CMD_DEV_BIF_GET_PCIE_POWER_CONTROL_MASK,
    ctrl_ext::CMD_DEV_GPU_GET_VIRTUALIZATION_SWITCH,
    ctrl_ext::CMD_DEV_CIPHER_AES_ENCRYPT,
    ctrl_ext::CMD_DEV_CIPHER_SESSION_KEY,
    ctrl_ext::CMD_DEV_CIPHER_SESSION_KEY_STATUS,
    ctrl_ext::CMD_DEV_DMA_GET_CAPS,
    ctrl_ext::CMD_DEV_DMA_SET_DEFAULT_VASPACE,
    ctrl_ext::CMD_GPU_GET_ENGINE_PARTNER_LIST_2360,
    ctrl_ext::CMD_GPU_GET_COMPUTE_SWIZZLE_ID,
    ctrl_ext::CMD_GPU_UNSUPPORTED_01B1,
    ctrl_ext::CMD_GPU_UNSUPPORTED_01E3,
    ctrl_ext::CMD_GPU_SET_POWER_FEATURE_543E,
    ctrl_ext::CMD_GPU_GET_STATE_9B8_F4,
    ctrl_ext::CMD_GPU_EXEC_9B8_F6,
    ctrl_ext::CMD_GPU_EXEC_9B8_F7,
    ctrl_ext::CMD_GPU_SET_9B8_F8,
    ctrl_ext::CMD_GPU_RESET_9B8_F9,
    ctrl_ext::CMD_TIMER_CANCEL,
    ctrl_ext::CMD_CIPHER_AES_ENCRYPT,
    ctrl_ext::CMD_CIPHER_SESSION_KEY,
    ctrl_ext::CMD_CIPHER_SESSION_KEY_STATUS,
    ctrl_ext::CMD_INTERNAL_DISP_0A01,
    ctrl_ext::CMD_INTERNAL_NVLINK_GET_306D0,
    ctrl_ext::CMD_INTERNAL_PERF_CHECK_1FF8,
    ctrl_ext::CMD_INTERNAL_DISP_0A4B,
    ctrl_ext::CMD_INTERNAL_LOOKUP_DEVID_0A55,
    ctrl_ext::CMD_INTERNAL_2360_0A57,
    ctrl_ext::CMD_INTERNAL_ZERO_UNSUP_0A5C,
    ctrl_ext::CMD_INTERNAL_NVLINK_SET_30558,
    ctrl_ext::CMD_INTERNAL_PERF_GET_8F1F0,
    ctrl_ext::CMD_INTERNAL_NVLINK_GET_830,
    ctrl_ext::CMD_INTERNAL_NVLINK_SET_809,
    ctrl_ext::CMD_INTERNAL_PERF_CLEAR_8AA2C,
    ctrl_ext::CMD_INTERNAL_BIF_GET_95C,
    ctrl_ext::CMD_INTERNAL_GSP_GET_LOG_0ADA,
    ctrl_ext::CMD_INTERNAL_NOOP_0AE4,
    ctrl_ext::CMD_INTERNAL_NOOP_0AE9,
    ctrl_ext::CMD_INTERNAL_DISP_0AF0,
    ctrl_ext::CMD_INTERNAL_UNSUP_0AFA,
    ctrl_ext::CMD_FIFO_UNSUP_1103,
    ctrl_ext::CMD_GR_NOOP_123A,
    ctrl_ext::CMD_FB_GET_COMPRESSION_CAPS_1352,
    ctrl_ext::CMD_FB_UNSUP_1361,
    ctrl_ext::CMD_MC_GET_PRIV_INFO_170F,
    ctrl_ext::CMD_BUS_GET_PEX_UTIL_LIST_1821,
    ctrl_ext::CMD_VOLT_GET_RAIL_INFO_2605,
    ctrl_ext::CMD_VOLT_GET_DEVICE_INFO_2620,
    ctrl_ext::CMD_LPWR_GET_STATE_2806,
    ctrl_ext::CMD_NVLINK_UNSUP_3047,
    ctrl_ext::CMD_NVLINK_UNSUP_3053,
    ctrl_ext::CMD_NVLINK_UNSUP_3054,
    ctrl_ext::CMD_NVLINK_UNSUP_3055,
    ctrl_ext::CMD_NVLINK_UNSUP_3056,
    ctrl_ext::CMD_NVLINK_UNSUP_305C,
    ctrl_ext::CMD_NVLINK_UNSUP_305E,
    ctrl_ext::CMD_NVLINK_UNSUP_305F,
    ctrl_ext::CMD_NVLINK_UNSUP_3061,
    ctrl_ext::CMD_NVLINK_UNSUP_3062,
    ctrl_ext::CMD_NVLINK_UNSUP_3064,
    ctrl_ext::CMD_NVLINK_UNSUP_3065,
    ctrl_ext::CMD_NVLINK_UNSUP_3066,
    ctrl_ext::CMD_NVLINK_UNSUP_3068,
    ctrl_ext::CMD_NVLINK_UNSUP_3069,
    ctrl_ext::CMD_NVLINK_UNSUP_306A,
    ctrl_ext::CMD_NVLINK_UNSUP_306B,
    ctrl_ext::CMD_NVLINK_UNSUP_306C,
    ctrl_ext::CMD_NVLINK_UNSUP_306D,
    ctrl_ext::CMD_NVLINK_UNSUP_306E,
    ctrl_ext::CMD_NVLINK_UNSUP_306F,
    ctrl_ext::CMD_NVLINK_UNSUP_3070,
    ctrl_ext::CMD_NVLINK_UNSUP_3071,
    ctrl_ext::CMD_NVLINK_UNSUP_3072,
    ctrl_ext::CMD_NVLINK_UNSUP_3073,
    ctrl_ext::CMD_NVLINK_UNSUP_3075,
    ctrl_ext::CMD_NVLINK_UNSUP_3076,
    ctrl_ext::CMD_NVLINK_UNSUP_3077,
    ctrl_ext::CMD_NVLINK_UNSUP_3078,
    ctrl_ext::CMD_NVLINK_UNSUP_3079,
    ctrl_ext::CMD_NVLINK_UNSUP_307A,
    ctrl_ext::CMD_NVLINK_UNSUP_307B,
    ctrl_ext::CMD_NVLINK_UNSUP_307C,
    ctrl_ext::CMD_NVLINK_UNSUP_307D,
    ctrl_ext::CMD_NVLINK_UNSUP_307E,
    ctrl_ext::CMD_NVLINK_UNSUP_307F,
    ctrl_ext::CMD_NVLINK_UNSUP_3080,
    ctrl_ext::CMD_NVLINK_UNSUP_3085,
    ctrl_ext::CMD_NVLINK_UNSUP_3090,
    ctrl_ext::CMD_NVLINK_UNSUP_3093,
    ctrl_ext::CMD_NVLINK_UNSUP_3094,
    ctrl_ext::CMD_NVLINK_UNSUP_3096,
    ctrl_ext::CMD_ECC_UNSUP_3403,
    ctrl_ext::CMD_GSP_UNSUP_3602,
    ctrl_ext::CMD_GSP_UNSUP_3603,
    ctrl_ext::CMD_GSP_UNSUP_3604,
    ctrl_ext::CMD_VGPU_UNSUP_4001,
    ctrl_ext::CMD_VGPU_SET_FLAG_400B,
    ctrl_ext::CMD_THERM_GET_ZERO_8524,
    ctrl_ext::CMD_BIOS_GET_TABLE_880A,
    ctrl_ext::CMD_BIOS_GET_BOARD_880F,
    ctrl_ext::CMD_PERF_GET_MON_A029,
    ctrl_ext::CMD_PERF_GET_CAPS_A02E,
    ctrl_ext::CMD_PERF_GET_INFO_A034,
    ctrl_ext::CMD_PERF_GET_INFO_A06D,
    ctrl_ext::CMD_PERF_GET_LIMITS_A088,
    ctrl_ext::CMD_PERF_GENERIC_A0B2,
    ctrl_ext::CMD_PERF_SET_LIMIT_E0D0,
    ctrl_ext::CMD_PMGR_QUERY_A635,
    ctrl_ext::CMD_LPWR_GET_FEATURE_A709,
    ctrl_ext::CMD_LPWR_GET_COUNTERS_A70C,
    ctrl_ext::CMD_MISC_UNSUP_C602,
    ctrl_ext::CMD_MISC_UNSUP_C603,
    ctrl_ext::CMD_MISC_UNSUP_C722,
    ctrl_ext::CMD_MISC_UNSUP_E636,
    ctrl_ext::CMD_MISC_GET_STATS_E805,
    ctrl_ext2::CMD_DEV_CIPHER_1207,
    ctrl_ext2::CMD_DEV_CIPHER_1208,
    ctrl_ext2::CMD_GPU_0160,
    ctrl_ext2::CMD_GPU_0165,
    ctrl_ext2::CMD_GPU_0169,
    ctrl_ext2::CMD_GPU_0173,
    ctrl_ext2::CMD_GPU_01AA,
    ctrl_ext2::CMD_GPU_01AB,
    ctrl_ext2::CMD_GPU_01AC,
    ctrl_ext2::CMD_GPU_01AD,
    ctrl_ext2::CMD_EVENT_0302,
    ctrl_ext2::CMD_BIOS_0807,
    ctrl_ext2::CMD_BIOS_080B,
    ctrl_ext2::CMD_CIPHER_0907,
    ctrl_ext2::CMD_CIPHER_0908,
    ctrl_ext2::CMD_INTERNAL_0A4C,
    ctrl_ext2::CMD_INTERNAL_0A7E,
    ctrl_ext2::CMD_INTERNAL_0AAE,
    ctrl_ext2::CMD_INTERNAL_0AB4,
    ctrl_ext2::CMD_INTERNAL_0ABD,
    ctrl_ext2::CMD_INTERNAL_0AC7,
    ctrl_ext2::CMD_INTERNAL_0AC8,
    ctrl_ext2::CMD_INTERNAL_0AD4,
    ctrl_ext2::CMD_INTERNAL_0AD5,
    ctrl_ext2::CMD_INTERNAL_0AD6,
    ctrl_ext2::CMD_INTERNAL_0ADE,
    ctrl_ext2::CMD_INTERNAL_0AE7,
    ctrl_ext2::CMD_INTERNAL_B_0B01,
    ctrl_ext2::CMD_INTERNAL_B_0B08,
    ctrl_ext2::CMD_FB_1353,
    ctrl_ext2::CMD_RC_2213,
    ctrl_ext2::CMD_FLA_270E,
    ctrl_ext2::CMD_LPWR_2802,
    ctrl_ext2::CMD_CE_2A06,
    ctrl_ext2::CMD_CE_2A11,
    ctrl_ext2::CMD_NVLINK_3038,
    ctrl_ext2::CMD_NVLINK_3040,
    ctrl_ext2::CMD_NVLINK_3074,
    ctrl_ext2::CMD_NVLINK_3089,
    ctrl_ext2::CMD_NVLINK_308A,
    ctrl_ext2::CMD_NVLINK_308C,
    ctrl_ext2::CMD_NVLINK_308D,
    ctrl_ext2::CMD_NVLINK_308E,
    ctrl_ext2::CMD_NVLINK_308F,
    ctrl_ext2::CMD_NVLINK_3091,
    ctrl_ext2::CMD_NVLINK_3095,
    ctrl_ext2::CMD_NVLINK_309A,
    ctrl_ext2::CMD_NVLINK_309B,
    ctrl_ext2::CMD_ECC_3400,
    ctrl_ext2::CMD_HSHUB_3D08,
    ctrl_ext2::CMD_GPU_81_8161,
    ctrl_ext2::CMD_THERM_852F,
    ctrl_ext2::CMD_THERM_8533,
    ctrl_ext2::CMD_THERM_853C,
    ctrl_ext2::CMD_THERM_8540,
    ctrl_ext2::CMD_THERM_8547,
    ctrl_ext2::CMD_THERM_8548,
    ctrl_ext2::CMD_THERM_8549,
    ctrl_ext2::CMD_CLK_901B,
    ctrl_ext2::CMD_CLK_901C,
    ctrl_ext2::CMD_CLK_9021,
    ctrl_ext2::CMD_CLK_9022,
    ctrl_ext2::CMD_CLK_902E,
    ctrl_ext2::CMD_CLK_9033,
    ctrl_ext2::CMD_CLK_9034,
    ctrl_ext2::CMD_CLK_9035,
    ctrl_ext2::CMD_CLK_9044,
    ctrl_ext2::CMD_CLK_9046,
    ctrl_ext2::CMD_CLK_9061,
    ctrl_ext2::CMD_CLK_9070,
    ctrl_ext2::CMD_CLK_9071,
    ctrl_ext2::CMD_CLK_9072,
    ctrl_ext2::CMD_CLK_9074,
    ctrl_ext2::CMD_CLK_9079,
    ctrl_ext2::CMD_CLK_907B,
    ctrl_ext2::CMD_CLK_907D,
    ctrl_ext2::CMD_CLK_907E,
    ctrl_ext2::CMD_CLK_907F,
    ctrl_ext2::CMD_CLK_9081,
    ctrl_ext2::CMD_CLK_9083,
    ctrl_ext2::CMD_CLK_9085,
    ctrl_ext2::CMD_CLK_9087,
    ctrl_ext2::CMD_PERF_A00D,
    ctrl_ext2::CMD_PERF_A022,
    ctrl_ext2::CMD_PERF_A024,
    ctrl_ext2::CMD_PERF_A028,
    ctrl_ext2::CMD_PERF_A033,
    ctrl_ext2::CMD_PERF_A039,
    ctrl_ext2::CMD_PERF_A03B,
    ctrl_ext2::CMD_PERF_A066,
    ctrl_ext2::CMD_PERF_A090,
    ctrl_ext2::CMD_PERF_A09F,
    ctrl_ext2::CMD_PERF_A0B1,
    ctrl_ext2::CMD_PERF_A0B5,
    ctrl_ext2::CMD_PERF_A0C0,
    ctrl_ext2::CMD_PERF_A0C2,
    ctrl_ext2::CMD_PERF_A0C6,
    ctrl_ext2::CMD_PERF_A0C8,
    ctrl_ext2::CMD_PERF_A0CC,
    ctrl_ext2::CMD_PERF_A0CE,
    ctrl_ext2::CMD_PERF_A0D0,
    ctrl_ext2::CMD_PERF_A0D3,
    ctrl_ext2::CMD_PERF_A0D4,
    ctrl_ext2::CMD_PERF_A0E0,
    ctrl_ext2::CMD_PERF_A0E2,
    ctrl_ext2::CMD_PERF_A0E5,
    ctrl_ext2::CMD_PERF_A0E7,
    ctrl_ext2::CMD_PMGR_A639,
    ctrl_ext2::CMD_PMGR_A63A,
    ctrl_ext2::CMD_PMGR_A63B,
    ctrl_ext2::CMD_PMGR_A640,
    ctrl_ext2::CMD_PMGR_A641,
    ctrl_ext2::CMD_LPWR_A7_A704,
    ctrl_ext2::CMD_LPWR_A7_A708,
    ctrl_ext2::CMD_LPWR_A7_A70F,
    ctrl_ext2::CMD_VOLT_B2_B201,
    ctrl_ext2::CMD_VOLT_B2_B205,
    ctrl_ext2::CMD_VOLT_B2_B207,
    ctrl_ext2::CMD_VOLT_B2_B209,
    ctrl_ext2::CMD_VOLT_B2_B211,
    ctrl_ext2::CMD_VOLT_B2_B212,
    ctrl_ext2::CMD_VOLT_B2_B213,
    ctrl_ext2::CMD_VOLT_B2_B214,
    ctrl_ext2::CMD_PMGR_B7_B700,
    ctrl_ext2::CMD_PMGR_B7_B701,
    ctrl_ext2::CMD_PMGR_B7_B702,
    ctrl_ext2::CMD_THERM_C5_C53D,
    ctrl_ext2::CMD_CLK_D0_D01C,
    ctrl_ext2::CMD_CLK_D0_D036,
    ctrl_ext2::CMD_CLK_D0_D067,
    ctrl_ext2::CMD_CLK_D0_D07C,
    ctrl_ext2::CMD_CLK_D0_D080,
    ctrl_ext2::CMD_CLK_D0_D084,
    ctrl_ext2::CMD_CLK_D0_D088,
    ctrl_ext2::CMD_PERF_E0_E025,
    ctrl_ext2::CMD_PERF_E0_E02C,
    ctrl_ext2::CMD_PERF_E0_E038,
    ctrl_ext2::CMD_PERF_E0_E06F,
    ctrl_ext2::CMD_PERF_E0_E073,
    ctrl_ext2::CMD_PERF_E0_E086,
    ctrl_ext2::CMD_PERF_E0_E0A6,
    ctrl_ext2::CMD_PERF_E0_E0B0,
    ctrl_ext2::CMD_PERF_E0_E0C3,
    ctrl_ext2::CMD_PERF_E0_E0C7,
    ctrl_ext2::CMD_PERF_E0_E0C9,
    ctrl_ext2::CMD_PERF_E0_E0CA,
    ctrl_ext2::CMD_PERF_E0_E0CB,
    ctrl_ext2::CMD_PERF_E0_E0CF,
    ctrl_ext2::CMD_PERF_E0_E0E3,
    ctrl_ext2::CMD_PMGR_E6_E63A,
    ctrl_ext2::CMD_VOLT_F2_F208,
    ctrl_ext3::CMD_DEV_BIF_0102,
    ctrl_ext3::CMD_DEV_GR_1102,
    ctrl_ext3::CMD_DEV_GR_1110,
    ctrl_ext3::CMD_DEV_CIPHER_1204,
    ctrl_ext3::CMD_DEV_FB_1301,
    ctrl_ext3::CMD_DEV_HOST_1401,
    ctrl_ext3::CMD_DEV_FIFO_1701,
    ctrl_ext3::CMD_DEV_DMA_1815,
    ctrl_ext3::CMD_DEV_OS_1E01,
    ctrl_ext3::CMD_GPU_0112,
    ctrl_ext3::CMD_GPU_0123,
    ctrl_ext3::CMD_GPU_0124,
    ctrl_ext3::CMD_GPU_013B,
    ctrl_ext3::CMD_GPU_013D,
    ctrl_ext3::CMD_GPU_0147,
    ctrl_ext3::CMD_GPU_0149,
    ctrl_ext3::CMD_GPU_014D,
    ctrl_ext3::CMD_GPU_015B,
    ctrl_ext3::CMD_GPU_0162,
    ctrl_ext3::CMD_GPU_0164,
    ctrl_ext3::CMD_GPU_016E,
    ctrl_ext3::CMD_GPU_017C,
    ctrl_ext3::CMD_GPU_0182,
    ctrl_ext3::CMD_GPU_0185,
    ctrl_ext3::CMD_GPU_0186,
    ctrl_ext3::CMD_GPU_0187,
    ctrl_ext3::CMD_GPU_018C,
    ctrl_ext3::CMD_GPU_018E,
    ctrl_ext3::CMD_GPU_0191,
    ctrl_ext3::CMD_GPU_0194,
    ctrl_ext3::CMD_GPU_0197,
    ctrl_ext3::CMD_GPU_019B,
    ctrl_ext3::CMD_GPU_01AF,
    ctrl_ext3::CMD_GPU_01B0,
    ctrl_ext3::CMD_I2C_0522,
    ctrl_ext3::CMD_GPIO_0610,
    ctrl_ext3::CMD_GPIO_0620,
    ctrl_ext3::CMD_CIPHER_0906,
    ctrl_ext3::CMD_INTERNAL_0A1B,
    ctrl_ext3::CMD_INTERNAL_0A1D,
    ctrl_ext3::CMD_INTERNAL_0A42,
    ctrl_ext3::CMD_INTERNAL_0A4E,
    ctrl_ext3::CMD_INTERNAL_0A64,
    ctrl_ext3::CMD_INTERNAL_0A76,
    ctrl_ext3::CMD_INTERNAL_0A77,
    ctrl_ext3::CMD_INTERNAL_0A79,
    ctrl_ext3::CMD_INTERNAL_0A7F,
    ctrl_ext3::CMD_INTERNAL_0A88,
    ctrl_ext3::CMD_INTERNAL_0A8A,
    ctrl_ext3::CMD_INTERNAL_0A8B,
    ctrl_ext3::CMD_INTERNAL_0A8C,
    ctrl_ext3::CMD_INTERNAL_0A8D,
    ctrl_ext3::CMD_INTERNAL_0A91,
    ctrl_ext3::CMD_INTERNAL_0AA3,
    ctrl_ext3::CMD_INTERNAL_0AA5,
    ctrl_ext3::CMD_INTERNAL_0AA8,
    ctrl_ext3::CMD_INTERNAL_0AAA,
    ctrl_ext3::CMD_INTERNAL_0AAF,
    ctrl_ext3::CMD_INTERNAL_0AB1,
    ctrl_ext3::CMD_INTERNAL_0AB3,
    ctrl_ext3::CMD_INTERNAL_0ACD,
    ctrl_ext3::CMD_INTERNAL_0ACE,
    ctrl_ext3::CMD_INTERNAL_0ACF,
    ctrl_ext3::CMD_INTERNAL_0AD9,
    ctrl_ext3::CMD_INTERNAL_0ADC,
    ctrl_ext3::CMD_INTERNAL_0AE1,
    ctrl_ext3::CMD_INTERNAL_0AE2,
    ctrl_ext3::CMD_INTERNAL_0AED,
    ctrl_ext3::CMD_INTERNAL_0AFE,
    ctrl_ext3::CMD_INTERNAL_0AFF,
    ctrl_ext3::CMD_GR_1118,
    ctrl_ext3::CMD_GR_1123,
    ctrl_ext3::CMD_GR_1124,
    ctrl_ext3::CMD_GR12_1206,
    ctrl_ext3::CMD_GR12_1213,
    ctrl_ext3::CMD_GR12_121E,
    ctrl_ext3::CMD_GR12_122D,
    ctrl_ext3::CMD_GR12_1230,
    ctrl_ext3::CMD_GR12_1239,
    ctrl_ext3::CMD_GR12_123C,
    ctrl_ext3::CMD_GR12_123D,
    ctrl_ext3::CMD_FB_1320,
    ctrl_ext3::CMD_FB_1336,
    ctrl_ext3::CMD_FB_133B,
    ctrl_ext3::CMD_FB_1357,
    ctrl_ext3::CMD_BUS_1825,
    ctrl_ext3::CMD_RC_2204,
    ctrl_ext3::CMD_NVD_2300,
    ctrl_ext3::CMD_NVD_2301,
    ctrl_ext3::CMD_NVD_2302,
    ctrl_ext3::CMD_NVD_2303,
    ctrl_ext3::CMD_NVD24_240B,
    ctrl_ext3::CMD_DMA_2503,
    ctrl_ext3::CMD_PMGR26_2609,
    ctrl_ext3::CMD_FLA_270C,
    ctrl_ext3::CMD_LPWR_2801,
    ctrl_ext3::CMD_CE_2A02,
    ctrl_ext3::CMD_CE_2A07,
    ctrl_ext3::CMD_CE_2A08,
    ctrl_ext3::CMD_CE_2A09,
    ctrl_ext3::CMD_CE_2A0B,
    ctrl_ext3::CMD_CE_2A0C,
    ctrl_ext3::CMD_CE_2A0E,
    ctrl_ext3::CMD_CE_2A0F,
    ctrl_ext3::CMD_CE_2A12,
    ctrl_ext3::CMD_NVLINK_3003,
    ctrl_ext3::CMD_NVLINK_3004,
    ctrl_ext3::CMD_NVLINK_3005,
    ctrl_ext3::CMD_NVLINK_3009,
    ctrl_ext3::CMD_NVLINK_3010,
    ctrl_ext3::CMD_NVLINK_3011,
    ctrl_ext3::CMD_NVLINK_3015,
    ctrl_ext3::CMD_NVLINK_3018,
    ctrl_ext3::CMD_NVLINK_3039,
    ctrl_ext3::CMD_NVLINK_303C,
    ctrl_ext3::CMD_NVLINK_303D,
    ctrl_ext3::CMD_NVLINK_303E,
    ctrl_ext3::CMD_NVLINK_303F,
    ctrl_ext3::CMD_NVLINK_3050,
    ctrl_ext3::CMD_NVLINK_3051,
    ctrl_ext3::CMD_NVLINK_3052,
    ctrl_ext3::CMD_NVLINK_3081,
    ctrl_ext3::CMD_NVLINK_3082,
    ctrl_ext3::CMD_FIFO_3101,
    ctrl_ext3::CMD_FIFO_3118,
    ctrl_ext3::CMD_FIFO_3120,
    ctrl_ext3::CMD_FIFO_3122,
    ctrl_ext3::CMD_FIFO_3123,
    ctrl_ext3::CMD_FIFO_3126,
    ctrl_ext3::CMD_FIFO_3127,
    ctrl_ext3::CMD_FIFO_3128,
    ctrl_ext3::CMD_FIFO_3129,
    ctrl_ext3::CMD_FIFO_3130,
    ctrl_ext3::CMD_ECC_3402,
    ctrl_ext3::CMD_ECC_3406,
    ctrl_ext3::CMD_NVJPG_3504,
    ctrl_ext3::CMD_BIF3B_3B01,
    ctrl_ext3::CMD_BIF3B_3B02,
    ctrl_ext3::CMD_HSHUB_3D01,
    ctrl_ext3::CMD_HSHUB_3D02,
    ctrl_ext4::CMD_VGPU_4003,
    ctrl_ext4::CMD_VGPU_400A,
    ctrl_ext4::CMD_HSHUB41_4101,
    ctrl_ext4::CMD_HSHUB41_4102,
    ctrl_ext4::CMD_SMC_4201,
    ctrl_ext4::CMD_THERM_8501,
    ctrl_ext4::CMD_THERM_8513,
    ctrl_ext4::CMD_THERM_852B,
    ctrl_ext4::CMD_THERM_852E,
    ctrl_ext4::CMD_THERM_8530,
    ctrl_ext4::CMD_THERM_8532,
    ctrl_ext4::CMD_THERM_8534,
    ctrl_ext4::CMD_THERM_8537,
    ctrl_ext4::CMD_THERM_8539,
    ctrl_ext4::CMD_THERM_853E,
    ctrl_ext4::CMD_THERM_8543,
    ctrl_ext4::CMD_THERM_8544,
    ctrl_ext4::CMD_THERM_8545,
    ctrl_ext4::CMD_CLK_9005,
    ctrl_ext4::CMD_CLK_9006,
    ctrl_ext4::CMD_CLK_9014,
    ctrl_ext4::CMD_CLK_9018,
    ctrl_ext4::CMD_CLK_901D,
    ctrl_ext4::CMD_CLK_901E,
    ctrl_ext4::CMD_CLK_901F,
    ctrl_ext4::CMD_CLK_9023,
    ctrl_ext4::CMD_CLK_9025,
    ctrl_ext4::CMD_CLK_9026,
    ctrl_ext4::CMD_CLK_9027,
    ctrl_ext4::CMD_CLK_9029,
    ctrl_ext4::CMD_CLK_9030,
    ctrl_ext4::CMD_CLK_9037,
    ctrl_ext4::CMD_CLK_9042,
    ctrl_ext4::CMD_CLK_9045,
    ctrl_ext4::CMD_CLK_9062,
    ctrl_ext4::CMD_CLK_9063,
    ctrl_ext4::CMD_CLK_90A0,
    ctrl_ext4::CMD_CLK_90A1,
    ctrl_ext4::CMD_CLK_90A2,
    ctrl_ext4::CMD_CLK_90B0,
    ctrl_ext4::CMD_CLK_90B1,
    ctrl_ext4::CMD_CLK_90B2,
    ctrl_ext4::CMD_PERF_A00C,
    ctrl_ext4::CMD_PERF_A010,
    ctrl_ext4::CMD_PERF_A021,
    ctrl_ext4::CMD_PERF_A023,
    ctrl_ext4::CMD_PERF_A027,
    ctrl_ext4::CMD_PERF_A02D,
    ctrl_ext4::CMD_PERF_A035,
    ctrl_ext4::CMD_PERF_A036,
    ctrl_ext4::CMD_PERF_A037,
    ctrl_ext4::CMD_PERF_A03C,
    ctrl_ext4::CMD_PERF_A03D,
    ctrl_ext4::CMD_PERF_A03E,
    ctrl_ext4::CMD_PERF_A03F,
    ctrl_ext4::CMD_PERF_A064,
    ctrl_ext4::CMD_PERF_A06B,
    ctrl_ext4::CMD_PERF_A070,
    ctrl_ext4::CMD_PERF_A071,
    ctrl_ext4::CMD_PERF_A072,
    ctrl_ext4::CMD_PERF_A075,
    ctrl_ext4::CMD_PERF_A077,
    ctrl_ext4::CMD_PERF_A079,
    ctrl_ext4::CMD_PERF_A07F,
    ctrl_ext4::CMD_PERF_A082,
    ctrl_ext4::CMD_PERF_A08B,
    ctrl_ext4::CMD_PERF_A095,
    ctrl_ext4::CMD_PERF_A0A9,
    ctrl_ext4::CMD_PERF_A0B3,
    ctrl_ext4::CMD_PERF_A0B6,
    ctrl_ext4::CMD_PERF_A0BE,
    ctrl_ext4::CMD_PERF_A0BF,
    ctrl_ext4::CMD_PERF_A0C1,
    ctrl_ext4::CMD_PERF_A0C4,
    ctrl_ext4::CMD_PERF_A0D1,
    ctrl_ext4::CMD_PERF_A0D5,
    ctrl_ext4::CMD_PERF_A0D7,
    ctrl_ext4::CMD_PERF_A0E9,
    ctrl_ext4::CMD_PERF_A0F1,
    ctrl_ext4::CMD_PERF_A0F2,
    ctrl_ext4::CMD_PERF_A0F3,
    ctrl_ext4::CMD_PMGR_A3_A30C,
    ctrl_ext4::CMD_PMGR_A601,
    ctrl_ext4::CMD_PMGR_A602,
    ctrl_ext4::CMD_PMGR_A60B,
    ctrl_ext4::CMD_PMGR_A610,
    ctrl_ext4::CMD_PMGR_A611,
    ctrl_ext4::CMD_PMGR_A616,
    ctrl_ext4::CMD_PMGR_A619,
    ctrl_ext4::CMD_PMGR_A61C,
    ctrl_ext4::CMD_PMGR_A620,
    ctrl_ext4::CMD_PMGR_A621,
    ctrl_ext4::CMD_PMGR_A624,
    ctrl_ext4::CMD_PMGR_A629,
    ctrl_ext4::CMD_PMGR_A62B,
    ctrl_ext4::CMD_PMGR_A630,
    ctrl_ext4::CMD_PMGR_A631,
    ctrl_ext4::CMD_PMGR_A632,
    ctrl_ext4::CMD_PMGR_A637,
    ctrl_ext4::CMD_PMGR_A638,
    ctrl_ext4::CMD_PMGR_A63C,
    ctrl_ext4::CMD_PMGR_A63D,
    ctrl_ext4::CMD_PMGR_A63E,
    ctrl_ext4::CMD_LPWR_A7_A702,
    ctrl_ext4::CMD_LPWR_A7_A703,
    ctrl_ext4::CMD_LPWR_A7_A707,
    ctrl_ext4::CMD_LPWR_A7_A70A,
    ctrl_ext4::CMD_LPWR_A8_A801,
    ctrl_ext4::CMD_VOLT_B2_B202,
    ctrl_ext4::CMD_VOLT_B2_B210,
    ctrl_ext4::CMD_VOLT_B2_B216,
    ctrl_ext4::CMD_VOLT_B2_B217,
    ctrl_ext4::CMD_VOLT_B2_B218,
    ctrl_ext4::CMD_ECC_B4_B401,
    ctrl_ext4::CMD_ECC_B4_B407,
    ctrl_ext4::CMD_THERM_C5_C52D,
    ctrl_ext4::CMD_THERM_C5_C531,
    ctrl_ext4::CMD_THERM_C5_C535,
    ctrl_ext4::CMD_THERM_C5_C541,
    ctrl_ext4::CMD_CLK_D0_D020,
    ctrl_ext4::CMD_CLK_D0_D024,
    ctrl_ext4::CMD_CLK_D0_D028,
    ctrl_ext4::CMD_CLK_D0_D031,
    ctrl_ext4::CMD_CLK_D0_D041,
    ctrl_ext4::CMD_CLK_D0_D047,
    ctrl_ext4::CMD_CLK_D0_D073,
    ctrl_ext4::CMD_CLK_D0_D0A3,
    ctrl_ext4::CMD_CLK_D0_D0B3,
    ctrl_ext4::CMD_PERF_E0_E06C,
    ctrl_ext4::CMD_PERF_E0_E0AA,
    ctrl_ext4::CMD_PERF_E0_E0AB,
    ctrl_ext4::CMD_PERF_E0_E0AE,
    ctrl_ext4::CMD_PERF_E0_E0AF,
    ctrl_ext4::CMD_PERF_E0_E0B4,
    ctrl_ext4::CMD_PERF_E0_E0B7,
    ctrl_ext4::CMD_PERF_E0_E0D6,
    ctrl_ext4::CMD_PERF_E0_E0E4,
    ctrl_ext4::CMD_PERF_E0_E0E5,
    ctrl_ext4::CMD_PERF_E0_E0F4,
    ctrl_ext4::CMD_PMGR_E6_E61B,
    ctrl_ext4::CMD_PMGR_E6_E61E,
    ctrl_ext4::CMD_PMGR_E6_E62A,
    ctrl_ext4::CMD_PMGR_E6_E63B,
    ctrl_ext4::CMD_LPWR_E8_E802,
    ctrl_ext4::CMD_VOLT_F2_F212,
    ctrl_ext4::CMD_VOLT_F2_F214,
    ctrl_ext4::CMD_VOLT_F2_F219,
    ctrl_ext5::CMD_DEV_GPU_028D,
    ctrl_ext5::CMD_DEV_GPU_0294,
    ctrl_ext5::CMD_DEV_GPU_0297,
    ctrl_ext5::CMD_DEV_FIFO_1107,
    ctrl_ext5::CMD_DEV_FIFO_1108,
    ctrl_ext5::CMD_DEV_GR_CAPS_V2,
    ctrl_ext5::CMD_DEV_FB_1303,
    ctrl_ext5::CMD_DEV_FIFO17_1707,
    ctrl_ext5::CMD_DEV_FIFO17_170E,
    ctrl_ext5::CMD_DEV_FIFO17_1713,
    ctrl_ext5::CMD_DEV_FIFO17_1714,
    ctrl_ext5::CMD_DEV_DMA_1805,
    ctrl_ext5::CMD_DEV_DMA_1813,
    ctrl_ext5::CMD_DEV_DMA_1814,
    ctrl_ext5::CMD_DEV_GR1B_1B02,
    ctrl_ext5::CMD_DEV_BSP_1C02,
    ctrl_ext5::CMD_DEV_MSENC_1F02,
    ctrl_ext5::CMD_DEV_INTERNAL_2002,
    ctrl_ext5::CMD_DEV_INTERNAL_2003,
    ctrl_ext5::CMD_DEV_INTERNAL_2004,
    ctrl_ext5::CMD_DEV_INTERNAL_2005,
    ctrl_ext5::CMD_DEV_INTERNAL_2007,
    ctrl_ext5::CMD_DEV_INTERNAL_2008,
    ctrl_ext5::CMD_DEV_INTERNAL_2009,
    ctrl_ext5::CMD_DEV_INTERNAL_2045,
    ctrl_ext5::CMD_DEV_INTERNAL_2046,
    ctrl_ext5::CMD_DEV_PERF99_9904,
    ctrl_ext5::CMD_DEV_PERF99_9905,
    ctrl_ext5::CMD_DEV_PERF99_9906,
    ctrl_ext5::CMD_DEV_PERF99_9908,
    ctrl_ext5::CMD_DEV_PERF99_9910,
    ctrl_ext5::CMD_GPU_012D,
    ctrl_ext5::CMD_GPU_0134,
    ctrl_ext5::CMD_GPU_0136,
    ctrl_ext5::CMD_GPU_0140,
    ctrl_ext5::CMD_GPU_0153,
    ctrl_ext5::CMD_GPU_0154,
    ctrl_ext5::CMD_GPU_015F,
    ctrl_ext5::CMD_GPU_0168,
    ctrl_ext5::CMD_GPU_016B,
    ctrl_ext5::CMD_GPU_016C,
    ctrl_ext5::CMD_GPU_016F,
    ctrl_ext5::CMD_GPU_0179,
    ctrl_ext5::CMD_GPU_017A,
    ctrl_ext5::CMD_GPU_0181,
    ctrl_ext5::CMD_GPU_0188,
    ctrl_ext5::CMD_GPU_018B,
    ctrl_ext5::CMD_GPU_019F,
    ctrl_ext5::CMD_GPU_01A0,
    ctrl_ext5::CMD_GPU_01A2,
    ctrl_ext5::CMD_GPU_01E5,
    ctrl_ext5::CMD_GPU_01F5,
    ctrl_ext5::CMD_I2C_0601,
    ctrl_ext5::CMD_I2C_0602,
    ctrl_ext5::CMD_I2C_0603,
    ctrl_ext5::CMD_I2C_0604,
    ctrl_ext5::CMD_MC_0808,
    ctrl_ext5::CMD_MC_0809,
    ctrl_ext5::CMD_MC_0810,
    ctrl_ext5::CMD_INTERNAL_0A02,
    ctrl_ext5::CMD_INTERNAL_0A03,
    ctrl_ext5::CMD_INTERNAL_0A04,
    ctrl_ext5::CMD_INTERNAL_0A05,
    ctrl_ext5::CMD_INTERNAL_0A06,
    ctrl_ext5::CMD_INTERNAL_0A07,
    ctrl_ext5::CMD_INTERNAL_0A08,
    ctrl_ext5::CMD_INTERNAL_0A09,
    ctrl_ext5::CMD_INTERNAL_0A0A,
    ctrl_ext5::CMD_INTERNAL_0A0C,
    ctrl_ext5::CMD_INTERNAL_0A0E,
    ctrl_ext5::CMD_INTERNAL_0A0F,
    ctrl_ext5::CMD_INTERNAL_0A10,
    ctrl_ext5::CMD_INTERNAL_0A11,
    ctrl_ext5::CMD_INTERNAL_0A12,
    ctrl_ext5::CMD_INTERNAL_0A13,
    ctrl_ext5::CMD_INTERNAL_0A14,
    ctrl_ext5::CMD_INTERNAL_0A17,
    ctrl_ext5::CMD_INTERNAL_0A1C,
    ctrl_ext5::CMD_INTERNAL_0A1E,
    ctrl_ext5::CMD_INTERNAL_0A1F,
    ctrl_ext5::CMD_INTERNAL_0A20,
    ctrl_ext5::CMD_INTERNAL_0A21,
    ctrl_ext5::CMD_INTERNAL_0A22,
    ctrl_ext5::CMD_INTERNAL_0A23,
    ctrl_ext5::CMD_INTERNAL_0A24,
    ctrl_ext5::CMD_INTERNAL_0A25,
    ctrl_ext5::CMD_INTERNAL_0A26,
    ctrl_ext5::CMD_INTERNAL_0A27,
    ctrl_ext5::CMD_INTERNAL_0A2A,
    ctrl_ext5::CMD_INTERNAL_0A2B,
    ctrl_ext5::CMD_INTERNAL_0A2C,
    ctrl_ext5::CMD_INTERNAL_0A2D,
    ctrl_ext5::CMD_INTERNAL_0A2E,
    ctrl_ext5::CMD_INTERNAL_0A2F,
    ctrl_ext5::CMD_INTERNAL_0A30,
    ctrl_ext5::CMD_INTERNAL_0A31,
    ctrl_ext5::CMD_INTERNAL_0A32,
    ctrl_ext5::CMD_INTERNAL_0A33,
    ctrl_ext5::CMD_INTERNAL_0A34,
    ctrl_ext5::CMD_INTERNAL_0A35,
    ctrl_ext5::CMD_INTERNAL_0A36,
    ctrl_ext5::CMD_INTERNAL_0A37,
    ctrl_ext5::CMD_INTERNAL_0A38,
    ctrl_ext5::CMD_INTERNAL_0A39,
    ctrl_ext5::CMD_INTERNAL_0A3A,
    ctrl_ext5::CMD_INTERNAL_0A3B,
    ctrl_ext5::CMD_INTERNAL_0A3C,
    ctrl_ext5::CMD_INTERNAL_0A3D,
    ctrl_ext5::CMD_INTERNAL_0A3F,
    ctrl_ext5::CMD_INTERNAL_0A40,
    ctrl_ext5::CMD_INTERNAL_0A41,
    ctrl_ext5::CMD_INTERNAL_0A43,
    ctrl_ext5::CMD_INTERNAL_0A44,
    ctrl_ext5::CMD_INTERNAL_0A46,
    ctrl_ext5::CMD_INTERNAL_0A47,
    ctrl_ext5::CMD_INTERNAL_0A48,
    ctrl_ext5::CMD_INTERNAL_0A49,
    ctrl_ext5::CMD_INTERNAL_0A4A,
    ctrl_ext5::CMD_INTERNAL_0A4D,
    ctrl_ext5::CMD_INTERNAL_0A4F,
    ctrl_ext5::CMD_INTERNAL_0A50,
    ctrl_ext5::CMD_INTERNAL_0A51,
    ctrl_ext5::CMD_INTERNAL_0A52,
    ctrl_ext5::CMD_INTERNAL_0A53,
    ctrl_ext5::CMD_INTERNAL_0A54,
    ctrl_ext5::CMD_INTERNAL_0A56,
    ctrl_ext5::CMD_INTERNAL_0A58,
    ctrl_ext5::CMD_INTERNAL_0A59,
    ctrl_ext5::CMD_INTERNAL_0A5A,
    ctrl_ext5::CMD_INTERNAL_0A5B,
    ctrl_ext5::CMD_INTERNAL_0A5D,
    ctrl_ext5::CMD_INTERNAL_0A5E,
    ctrl_ext5::CMD_INTERNAL_0A5F,
    ctrl_ext5::CMD_INTERNAL_0A60,
    ctrl_ext5::CMD_INTERNAL_0A61,
    ctrl_ext5::CMD_INTERNAL_0A62,
    ctrl_ext5::CMD_INTERNAL_0A63,
    ctrl_ext5::CMD_INTERNAL_0A65,
    ctrl_ext5::CMD_INTERNAL_0A66,
    ctrl_ext5::CMD_INTERNAL_0A67,
    ctrl_ext5::CMD_INTERNAL_0A68,
    ctrl_ext5::CMD_INTERNAL_0A6A,
    ctrl_ext5::CMD_INTERNAL_0A6B,
    ctrl_ext5::CMD_INTERNAL_0A6C,
    ctrl_ext5::CMD_INTERNAL_0A6D,
    ctrl_ext5::CMD_INTERNAL_0A6E,
    ctrl_ext5::CMD_INTERNAL_0A6F,
    ctrl_ext5::CMD_INTERNAL_0A70,
    ctrl_ext5::CMD_INTERNAL_0A71,
    ctrl_ext5::CMD_INTERNAL_0A72,
    ctrl_ext5::CMD_INTERNAL_0A73,
    ctrl_ext5::CMD_INTERNAL_0A74,
    ctrl_ext5::CMD_INTERNAL_0A75,
    ctrl_ext5::CMD_INTERNAL_0A78,
    ctrl_ext5::CMD_INTERNAL_0A7A,
    ctrl_ext5::CMD_INTERNAL_0A7B,
    ctrl_ext5::CMD_INTERNAL_0A81,
    ctrl_ext5::CMD_INTERNAL_0A82,
    ctrl_ext5::CMD_INTERNAL_0A83,
    ctrl_ext5::CMD_INTERNAL_0A84,
    ctrl_ext5::CMD_INTERNAL_0A85,
    ctrl_ext5::CMD_INTERNAL_0A86,
    ctrl_ext5::CMD_INTERNAL_0A87,
    ctrl_ext5::CMD_INTERNAL_0A89,
    ctrl_ext5::CMD_INTERNAL_0A8F,
    ctrl_ext5::CMD_INTERNAL_0A90,
    ctrl_ext5::CMD_INTERNAL_0A92,
    ctrl_ext5::CMD_INTERNAL_0A93,
    ctrl_ext5::CMD_INTERNAL_0A94,
    ctrl_ext5::CMD_INTERNAL_0A95,
    ctrl_ext5::CMD_INTERNAL_0A97,
    ctrl_ext5::CMD_INTERNAL_0A98,
    ctrl_ext5::CMD_INTERNAL_0A99,
    ctrl_ext5::CMD_INTERNAL_0A9A,
    ctrl_ext5::CMD_INTERNAL_0A9B,
    ctrl_ext5::CMD_INTERNAL_0A9C,
    ctrl_ext5::CMD_INTERNAL_0A9D,
    ctrl_ext5::CMD_INTERNAL_0A9E,
    ctrl_ext5::CMD_INTERNAL_0A9F,
    ctrl_ext5::CMD_INTERNAL_0AA0,
    ctrl_ext5::CMD_INTERNAL_0AA2,
    ctrl_ext5::CMD_INTERNAL_0AA6,
    ctrl_ext5::CMD_INTERNAL_0AA7,
    ctrl_ext5::CMD_INTERNAL_0AA9,
    ctrl_ext5::CMD_INTERNAL_0AAB,
    ctrl_ext5::CMD_INTERNAL_0AAC,
    ctrl_ext5::CMD_INTERNAL_0AAD,
    ctrl_ext5::CMD_INTERNAL_0AB2,
    ctrl_ext5::CMD_INTERNAL_0AB5,
    ctrl_ext5::CMD_INTERNAL_0AB6,
    ctrl_ext5::CMD_INTERNAL_0AB7,
    ctrl_ext5::CMD_INTERNAL_0AB8,
    ctrl_ext5::CMD_INTERNAL_0AB9,
    ctrl_ext5::CMD_INTERNAL_0ABA,
    ctrl_ext5::CMD_INTERNAL_0ABB,
    ctrl_ext5::CMD_INTERNAL_0ABE,
    ctrl_ext5::CMD_INTERNAL_0ABF,
    ctrl_ext5::CMD_INTERNAL_0AC0,
    ctrl_ext5::CMD_INTERNAL_0AC1,
    ctrl_ext5::CMD_INTERNAL_0AC2,
    ctrl_ext5::CMD_INTERNAL_0AC3,
    ctrl_ext5::CMD_INTERNAL_0AC4,
    ctrl_ext5::CMD_INTERNAL_0AC5,
    ctrl_ext5::CMD_INTERNAL_0AC6,
    ctrl_ext5::CMD_INTERNAL_0AC9,
    ctrl_ext5::CMD_INTERNAL_0ACA,
    ctrl_ext5::CMD_INTERNAL_0ACB,
    ctrl_ext5::CMD_INTERNAL_0ACC,
    ctrl_ext5::CMD_INTERNAL_0AD0,
    ctrl_ext5::CMD_INTERNAL_0AD1,
    ctrl_ext5::CMD_INTERNAL_0AD2,
    ctrl_ext5::CMD_INTERNAL_0AD3,
    ctrl_ext5::CMD_INTERNAL_0AD8,
    ctrl_ext5::CMD_INTERNAL_0ADB,
    ctrl_ext5::CMD_INTERNAL_0ADD,
    ctrl_ext5::CMD_INTERNAL_0ADF,
    ctrl_ext5::CMD_INTERNAL_0AE5,
    ctrl_ext5::CMD_INTERNAL_0AE6,
    ctrl_ext5::CMD_INTERNAL_0AE8,
    ctrl_ext5::CMD_INTERNAL_0AEA,
    ctrl_ext5::CMD_INTERNAL_0AEB,
    ctrl_ext5::CMD_INTERNAL_0AEC,
    ctrl_ext5::CMD_INTERNAL_0AEE,
    ctrl_ext5::CMD_INTERNAL_0AEF,
    ctrl_ext5::CMD_INTERNAL_0AF1,
    ctrl_ext5::CMD_INTERNAL_0AF2,
    ctrl_ext5::CMD_INTERNAL_0AF3,
    ctrl_ext5::CMD_INTERNAL_0AFB,
    ctrl_ext5::CMD_INTERNAL_0AFC,
    ctrl_ext5::CMD_INTERNAL_0AFD,
    ctrl_ext5::CMD_INTERNAL_0B_0B02,
    ctrl_ext5::CMD_INTERNAL_0B_0B03,
    ctrl_ext5::CMD_INTERNAL_0B_0B04,
    ctrl_ext5::CMD_INTERNAL_0B_0B05,
    ctrl_ext6::CMD_FIFO_1104,
    ctrl_ext6::CMD_FIFO_1109,
    ctrl_ext6::CMD_FIFO_110E,
    ctrl_ext6::CMD_FIFO_1110,
    ctrl_ext6::CMD_FIFO_1112,
    ctrl_ext6::CMD_FIFO_1116,
    ctrl_ext6::CMD_FIFO_111A,
    ctrl_ext6::CMD_FIFO_111B,
    ctrl_ext6::CMD_FIFO_1121,
    ctrl_ext6::CMD_FIFO_1122,
    ctrl_ext6::CMD_GR_1205,
    ctrl_ext6::CMD_GR_1207,
    ctrl_ext6::CMD_GR_1208,
    ctrl_ext6::CMD_GR_1209,
    ctrl_ext6::CMD_GR_120A,
    ctrl_ext6::CMD_GR_120E,
    ctrl_ext6::CMD_GR_120F,
    ctrl_ext6::CMD_GR_1211,
    ctrl_ext6::CMD_GR_1212,
    ctrl_ext6::CMD_GR_1215,
    ctrl_ext6::CMD_GR_121C,
    ctrl_ext6::CMD_GR_121D,
    ctrl_ext6::CMD_GR_121F,
    ctrl_ext6::CMD_GR_1220,
    ctrl_ext6::CMD_GR_1221,
    ctrl_ext6::CMD_GR_1222,
    ctrl_ext6::CMD_GR_1228,
    ctrl_ext6::CMD_GR_122C,
    ctrl_ext6::CMD_GR_1231,
    ctrl_ext6::CMD_GR_1232,
    ctrl_ext6::CMD_GR_1233,
    ctrl_ext6::CMD_GR_1235,
    ctrl_ext6::CMD_GR_1236,
    ctrl_ext6::CMD_GR_123B,
    ctrl_ext6::CMD_FB_1328,
    ctrl_ext6::CMD_FB_1338,
    ctrl_ext6::CMD_FB_133C,
    ctrl_ext6::CMD_FB_1344,
    ctrl_ext6::CMD_FB_1346,
    ctrl_ext6::CMD_FB_1347,
    ctrl_ext6::CMD_FB_1348,
    ctrl_ext6::CMD_FB_1351,
    ctrl_ext6::CMD_FB_1356,
    ctrl_ext6::CMD_FB_1358,
    ctrl_ext6::CMD_FB_1362,
    ctrl_ext6::CMD_MC17_170D,
    ctrl_ext6::CMD_BUS_1804,
    ctrl_ext6::CMD_BUS_1805,
    ctrl_ext6::CMD_BUS_1812,
    ctrl_ext6::CMD_BUS_1815,
    ctrl_ext6::CMD_BUS_1816,
    ctrl_ext6::CMD_BUS_1818,
    ctrl_ext6::CMD_BUS_1820,
    ctrl_ext6::CMD_BUS_1824,
    ctrl_ext6::CMD_BUS_1826,
    ctrl_ext6::CMD_BUS_1827,
    ctrl_ext6::CMD_BUS_1828,
    ctrl_ext6::CMD_BUS_182E,
    ctrl_ext6::CMD_BUS_182F,
    ctrl_ext6::CMD_BUS_1830,
    ctrl_ext6::CMD_BUS_1831,
    ctrl_ext6::CMD_BUS_1832,
    ctrl_ext6::CMD_PERF20_200B,
    ctrl_ext6::CMD_PERF20_205A,
    ctrl_ext6::CMD_PERF20_205B,
    ctrl_ext6::CMD_PERF20_205D,
    ctrl_ext6::CMD_PERF20_206F,
    ctrl_ext6::CMD_PERF20_2092,
    ctrl_ext6::CMD_PERF20_2093,
    ctrl_ext6::CMD_PERF20_2096,
    ctrl_ext6::CMD_RC_220D,
    ctrl_ext6::CMD_RC_220E,
    ctrl_ext6::CMD_NVD_2409,
    ctrl_ext6::CMD_PMGR26_2608,
    ctrl_ext6::CMD_PMGR26_2621,
    ctrl_ext6::CMD_CE_2A01,
    ctrl_ext6::CMD_CE_2A03,
    ctrl_ext6::CMD_NVLINK_3014,
    ctrl_ext6::CMD_NVLINK_3028,
    ctrl_ext6::CMD_NVLINK_3029,
    ctrl_ext6::CMD_NVLINK_303B,
    ctrl_ext6::CMD_NVLINK_3042,
    ctrl_ext6::CMD_NVLINK_3043,
    ctrl_ext6::CMD_NVLINK_3044,
    ctrl_ext6::CMD_NVLINK_3046,
    ctrl_ext6::CMD_NVLINK_3088,
    ctrl_ext6::CMD_NVLINK_308B,
    ctrl_ext6::CMD_LPWR31_3124,
    ctrl_ext6::CMD_LPWR31_3125,
    ctrl_ext6::CMD_ECC34_3405,
    ctrl_ext6::CMD_FLA_3501,
    ctrl_ext6::CMD_FLA_3503,
    ctrl_ext6::CMD_BIF3B_3B03,
    ctrl_ext6::CMD_HSHUB3D_3D03,
    ctrl_ext6::CMD_VGPU_4004,
    ctrl_ext6::CMD_VGPU_4005,
    ctrl_ext6::CMD_VGPU_4006,
    ctrl_ext6::CMD_VGPU_4007,
    ctrl_ext6::CMD_VGPU_4009,
    ctrl_ext6::CMD_VGPU_400C,
    ctrl_ext6::CMD_VGPU_400D,
    ctrl_ext6::CMD_VGPU_400E,
    ctrl_ext6::CMD_VGPU_400F,
    ctrl_ext6::CMD_HSHUB82_8203,
    ctrl_ext6::CMD_PERF_A042,
    ctrl_ext6::CMD_PERF_A043,
    ctrl_ext6::CMD_PERF_A0AB,
    ctrl_ext6::CMD_PERF_A0BC,
    ctrl_ext6::CMD_PERF_A0C5,
    ctrl_ext6::CMD_PERF_A0CD,
    ctrl_ext6::CMD_PERF_A0E6,
    ctrl_ext6::CMD_PERF_A0E8,
    ctrl_ext6::CMD_PERF_A0F5,
    ctrl_ext6::CMD_PMGR_A622,
    ctrl_ext6::CMD_PMGR_A643,
    ctrl_ext6::CMD_PMGR_A644,
    ctrl_ext6::CMD_PMGR_A645,
    ctrl_ext6::CMD_CTRL_2080A7_A7D7,
    ctrl_ext6::CMD_ECC_B4_B406,
    ctrl_ext6::CMD_CTRL_2080B7_B703,
    ctrl_ext6::CMD_CTRL_2080C6_C601,
    ctrl_ext6::CMD_CTRL_2080C7_C701,
    ctrl_ext6::CMD_PERF_E0_E019,
    ctrl_ext6::CMD_PERF_E0_E08A,
    ctrl_ext6::CMD_PERF_E0_E0E1,
    ctrl_ext6::CMD_PMGR_E6_E623,
    ctrl_ext6::CMD_PMGR_E6_E633,
    ctrl_ext6::CMD_PMGR_E6_E634,
    ctrl_ext6::CMD_PMGR_E6_E635,
    ctrl_ext6::CMD_PMGR_E6_E639,
    ctrl_ext7::CMD_ROOT_0102,
    ctrl_ext7::CMD_ROOT_0104,
    ctrl_ext7::CMD_ROOT_0106,
    ctrl_ext7::CMD_ROOT_0107,
    ctrl_ext7::CMD_ROOT_0108,
    ctrl_ext7::CMD_ROOT_0109,
    ctrl_ext7::CMD_ROOT_0110,
    ctrl_ext7::CMD_ROOT_0111,
    ctrl_ext7::CMD_ROOT_011A,
    ctrl_ext7::CMD_ROOT_011B,
    ctrl_ext7::CMD_ROOT_011F,
    ctrl_ext7::CMD_ROOT_0121,
    ctrl_ext7::CMD_ROOT_0122,
    ctrl_ext7::CMD_ROOT_0123,
    ctrl_ext7::CMD_ROOT_0124,
    ctrl_ext7::CMD_ROOT_012A,
    ctrl_ext7::CMD_ROOT_012B,
    ctrl_ext7::CMD_ROOT_012C,
    ctrl_ext7::CMD_ROOT_012D,
    ctrl_ext7::CMD_ROOT_012E,
    ctrl_ext7::CMD_ROOT_012F,
    ctrl_ext7::CMD_ROOT_0130,
    ctrl_ext7::CMD_ROOT_0132,
    ctrl_ext7::CMD_ROOT_0133,
    ctrl_ext7::CMD_ROOT_0134,
    ctrl_ext7::CMD_ROOT_0135,
    ctrl_ext7::CMD_ROOT_0137,
    ctrl_ext7::CMD_ROOT_0138,
    ctrl_ext7::CMD_ROOT_0139,
    ctrl_ext7::CMD_ROOT_013B,
    ctrl_ext7::CMD_ROOT_013C,
    ctrl_ext7::CMD_ROOT_013D,
    ctrl_ext7::CMD_ROOT_013F,
    ctrl_ext7::CMD_ROOT_0140,
    ctrl_ext7::CMD_ROOT_0141,
    ctrl_ext7::CMD_ROOT_0142,
    ctrl_ext7::CMD_ROOT_0143,
    ctrl_ext7::CMD_ROOT_0144,
    ctrl_ext7::CMD_ROOT_0145,
    ctrl_ext7::CMD_ROOT_0146,
    ctrl_ext7::CMD_ROOT_0147,
    ctrl_ext7::CMD_ROOT_0203,
    ctrl_ext7::CMD_ROOT_0204,
    ctrl_ext7::CMD_ROOT_0206,
    ctrl_ext7::CMD_ROOT_0210,
    ctrl_ext7::CMD_ROOT_0211,
    ctrl_ext7::CMD_ROOT_0212,
    ctrl_ext7::CMD_ROOT_0213,
    ctrl_ext7::CMD_ROOT_0217,
    ctrl_ext7::CMD_ROOT_0218,
    ctrl_ext7::CMD_ROOT_0219,
    ctrl_ext7::CMD_ROOT_021A,
    ctrl_ext7::CMD_ROOT_021C,
    ctrl_ext7::CMD_ROOT_021D,
    ctrl_ext7::CMD_ROOT_0230,
    ctrl_ext7::CMD_ROOT_0240,
    ctrl_ext7::CMD_ROOT_0250,
    ctrl_ext7::CMD_ROOT_0273,
    ctrl_ext7::CMD_ROOT_0274,
    ctrl_ext7::CMD_ROOT_0275,
    ctrl_ext7::CMD_ROOT_0276,
    ctrl_ext7::CMD_ROOT_0277,
    ctrl_ext7::CMD_ROOT_0278,
    ctrl_ext7::CMD_ROOT_0281,
    ctrl_ext7::CMD_ROOT_0282,
    ctrl_ext7::CMD_ROOT_0283,
    ctrl_ext7::CMD_ROOT_0285,
    ctrl_ext7::CMD_ROOT_0286,
    ctrl_ext7::CMD_ROOT_0287,
    ctrl_ext7::CMD_ROOT_0290,
    ctrl_ext7::CMD_ROOT_0301,
    ctrl_ext7::CMD_ROOT_0302,
    ctrl_ext7::CMD_ROOT_0488,
    ctrl_ext7::CMD_ROOT_0489,
    ctrl_ext7::CMD_ROOT_0501,
    ctrl_ext7::CMD_ROOT_0502,
    ctrl_ext7::CMD_ROOT_0601,
    ctrl_ext7::CMD_ROOT_0602,
    ctrl_ext7::CMD_ROOT_0603,
    ctrl_ext7::CMD_ROOT_0604,
    ctrl_ext7::CMD_ROOT_0605,
    ctrl_ext7::CMD_ROOT_0606,
    ctrl_ext7::CMD_ROOT_0607,
    ctrl_ext7::CMD_ROOT_0901,
    ctrl_ext7::CMD_ROOT_0902,
    ctrl_ext7::CMD_ROOT_0A01,
    ctrl_ext7::CMD_ROOT_0A02,
    ctrl_ext7::CMD_ROOT_0A03,
    ctrl_ext7::CMD_ROOT_0B01,
    ctrl_ext7::CMD_ROOT_0B03,
    ctrl_ext7::CMD_ROOT_0B04,
    ctrl_ext7::CMD_ROOT_0B05,
    ctrl_ext7::CMD_ROOT_0C02,
    ctrl_ext7::CMD_ROOT_0C03,
    ctrl_ext7::CMD_ROOT_0C04,
    ctrl_ext7::CMD_ROOT_0C05,
    ctrl_ext7::CMD_ROOT_0D02,
    ctrl_ext7::CMD_ROOT_0D03,
    ctrl_ext7::CMD_ROOT_0D05,
    ctrl_ext7::CMD_ROOT_0D06,
    ctrl_ext7::CMD_ROOT_0D07,
    ctrl_ext7::CMD_ROOT_0D08,
    ctrl_ext7::CMD_ROOT_3D02,
    ctrl_ext7::CMD_ROOT_3D05,
    ctrl_ext7::CMD_ROOT_3D06,
    ctrl_ext7::CMD_ROOT_3D08,
    ctrl_ext7::CMD_ROOT_3D0A,
    ctrl_ext7::CMD_ROOT_3D0B,
    ctrl_ext7::CMD_ROOT_3D0C,
    ctrl_ext7::CMD_DEV_0104,
    ctrl_ext7::CMD_DEV_0105,
    ctrl_ext7::CMD_DEV_0201,
    ctrl_ext7::CMD_DEV_0291,
    ctrl_ext7::CMD_DEV_0293,
    ctrl_ext7::CMD_DEV_0296,
    ctrl_ext7::CMD_DEV_1104,
    ctrl_ext7::CMD_DEV_1304,
    ctrl_ext7::CMD_DEV_1306,
    ctrl_ext7::CMD_DEV_170F,
    ctrl_ext7::CMD_DEV_1711,
    ctrl_ext7::CMD_DEV_1712,
    ctrl_ext7::CMD_DEV_1801,
    ctrl_ext7::CMD_DEV_1802,
    ctrl_ext7::CMD_DEV_1809,
    ctrl_ext7::CMD_DEV_180C,
    ctrl_ext7::CMD_DEV_180E,
    ctrl_ext7::CMD_DEV_180F,
    ctrl_ext7::CMD_DEV_1812,
    ctrl_ext7::CMD_DEV_1816,
    ctrl_ext7::CMD_DEV_1E02,
    ctrl_ext7::CMD_DEV_200A,
    ctrl_ext7::CMD_DEV_9907,
    ctrl_ext7::CMD_SUBDEV_0122,
    ctrl_ext7::CMD_SUBDEV_0125,
    ctrl_ext7::CMD_SUBDEV_0155,
    ctrl_ext7::CMD_SUBDEV_015A,
    ctrl_ext7::CMD_SUBDEV_0174,
    ctrl_ext7::CMD_SUBDEV_0175,
    ctrl_ext7::CMD_SUBDEV_0177,
    ctrl_ext7::CMD_SUBDEV_0198,
    ctrl_ext7::CMD_SUBDEV_01A6,
    ctrl_ext7::CMD_SUBDEV_01A9,
    ctrl_ext7::CMD_SUBDEV_01AE,
    ctrl_ext7::CMD_SUBDEV_01E6,
    ctrl_ext7::CMD_SUBDEV_01E8,
    ctrl_ext7::CMD_SUBDEV_01E9,
    ctrl_ext7::CMD_SUBDEV_0301,
    ctrl_ext7::CMD_SUBDEV_0303,
    ctrl_ext7::CMD_SUBDEV_0304,
    ctrl_ext7::CMD_SUBDEV_0305,
    ctrl_ext7::CMD_SUBDEV_0306,
    ctrl_ext7::CMD_SUBDEV_0308,
    ctrl_ext7::CMD_SUBDEV_0309,
    ctrl_ext7::CMD_SUBDEV_030A,
    ctrl_ext7::CMD_SUBDEV_0401,
    ctrl_ext7::CMD_SUBDEV_0403,
    ctrl_ext7::CMD_SUBDEV_0404,
    ctrl_ext7::CMD_SUBDEV_0407,
    ctrl_ext7::CMD_SUBDEV_0803,
    ctrl_ext7::CMD_SUBDEV_0806,
    ctrl_ext7::CMD_SUBDEV_080E,
    ctrl_ext7::CMD_SUBDEV_0A28,
    ctrl_ext7::CMD_SUBDEV_0A3E,
    ctrl_ext7::CMD_SUBDEV_0A69,
    ctrl_ext7::CMD_SUBDEV_1102,
    ctrl_ext7::CMD_SUBDEV_1108,
    ctrl_ext7::CMD_SUBDEV_110B,
    ctrl_ext7::CMD_SUBDEV_110C,
    ctrl_ext7::CMD_SUBDEV_110D,
    ctrl_ext7::CMD_SUBDEV_1111,
    ctrl_ext7::CMD_SUBDEV_1113,
    ctrl_ext7::CMD_SUBDEV_1115,
    ctrl_ext7::CMD_SUBDEV_1117,
    ctrl_ext7::CMD_SUBDEV_1119,
    ctrl_ext7::CMD_SUBDEV_1120,
    ctrl_ext7::CMD_SUBDEV_1219,
    ctrl_ext7::CMD_SUBDEV_1238,
    ctrl_ext7::CMD_SUBDEV_130C,
    ctrl_ext7::CMD_SUBDEV_130E,
    ctrl_ext7::CMD_SUBDEV_1310,
    ctrl_ext7::CMD_SUBDEV_1313,
    ctrl_ext7::CMD_SUBDEV_1337,
    ctrl_ext7::CMD_SUBDEV_133D,
    ctrl_ext7::CMD_SUBDEV_133E,
    ctrl_ext7::CMD_SUBDEV_133F,
    ctrl_ext7::CMD_SUBDEV_1340,
    ctrl_ext7::CMD_SUBDEV_1342,
    ctrl_ext7::CMD_SUBDEV_1350,
    ctrl_ext7::CMD_SUBDEV_1354,
    ctrl_ext7::CMD_SUBDEV_1355,
    ctrl_ext7::CMD_SUBDEV_1360,
    ctrl_ext7::CMD_SUBDEV_170E,
    ctrl_ext7::CMD_SUBDEV_1814,
    ctrl_ext7::CMD_SUBDEV_1822,
    ctrl_ext7::CMD_SUBDEV_1829,
    ctrl_ext7::CMD_SUBDEV_182D,
    ctrl_ext7::CMD_SUBDEV_2401,
    ctrl_ext7::CMD_SUBDEV_2402,
    ctrl_ext7::CMD_SUBDEV_240C,
    ctrl_ext7::CMD_SUBDEV_2502,
    ctrl_ext7::CMD_SUBDEV_2606,
    ctrl_ext7::CMD_SUBDEV_2607,
    ctrl_ext7::CMD_SUBDEV_270D,
    ctrl_ext7::CMD_SUBDEV_2A05,
    ctrl_ext7::CMD_SUBDEV_2A0D,
    ctrl_ext7::CMD_SUBDEV_3401,
    ctrl_ext7::CMD_SUBDEV_3502,
    ctrl_ext7::CMD_SUBDEV_3D07,
    ctrl_ext7::CMD_SUBDEV_900B,
    ctrl_ext7::CMD_SUBDEV_900F,
    ctrl_ext7::CMD_SUBDEV_9011,
    ctrl_ext7::CMD_SUBDEV_901A,
    ctrl_ext7::CMD_SUBDEV_902A,
    ctrl_ext7::CMD_SUBDEV_902B,
    ctrl_ext7::CMD_SUBDEV_902C,
    ctrl_ext7::CMD_SUBDEV_9032,
    ctrl_ext7::CMD_SUBDEV_9040,
    ctrl_ext7::CMD_SUBDEV_9067,
    ctrl_ext7::CMD_SUBDEV_A015,
    ctrl_ext7::CMD_SUBDEV_A091,
    ctrl_ext7::CMD_SUBDEV_A098,
    ctrl_ext7::CMD_SUBDEV_A099,
    ctrl_ext7::CMD_SUBDEV_A0AC,
    ctrl_ext7::CMD_SUBDEV_A0AD,
    ctrl_ext7::CMD_SUBDEV_A0B9,
    ctrl_ext7::CMD_SUBDEV_A0D2,
    ctrl_ext7::CMD_SUBDEV_A304,
    ctrl_ext7::CMD_SUBDEV_A305,
    ctrl_ext7::CMD_SUBDEV_A306,
    ctrl_ext7::CMD_SUBDEV_A625,
    ctrl_ext7::CMD_SUBDEV_A626,
    ctrl_ext7::CMD_SUBDEV_A642,
    ctrl_ext7::CMD_SUBDEV_D02D,
    ctrl_ext7::CMD_SUBDEV_E09A,
    ctrl_ext7::CMD_SUBDEV_E627,
    ctrl_ext8::CMD_GRCTX_0101,
    ctrl_ext8::CMD_GRCTX_0102,
    ctrl_ext8::CMD_GRCTX_0103,
    ctrl_ext8::CMD_GRCTX_0104,
    ctrl_ext8::CMD_GRCTX_0105,
    ctrl_ext8::CMD_GRCTX_0106,
    ctrl_ext8::CMD_GRCTX_0107,
    ctrl_ext8::CMD_GRCTX_0108,
    ctrl_ext8::CMD_GRCTX_010B,
    ctrl_ext8::CMD_GRCTX_010C,
    ctrl_ext8::CMD_SUBBIN_0101,
    ctrl_ext8::CMD_SUBBIN_0102,
    ctrl_ext8::CMD_SUBBIN_0103,
    ctrl_ext8::CMD_SUBBIN_0105,
    ctrl_ext8::CMD_SUBBIN_0106,
    ctrl_ext8::CMD_SUBBIN_0107,
    ctrl_ext8::CMD_SUBBIN_0109,
    ctrl_ext8::CMD_SUBBIN_010A,
    ctrl_ext8::CMD_SUBBIN_010B,
    ctrl_ext8::CMD_SUBBIN_010C,
    ctrl_ext8::CMD_SUBBIN_010D,
    ctrl_ext8::CMD_SUBBIN_010E,
    ctrl_ext8::CMD_SUBBIN_010F,
    ctrl_ext8::CMD_SUBBIN_0110,
    ctrl_ext8::CMD_SUBBIN_0111,
    ctrl_ext8::CMD_SUBBIN_0112,
    ctrl_ext8::CMD_SUBBIN_0113,
    ctrl_ext8::CMD_SUBBIN_0114,
    ctrl_ext8::CMD_DIAG_0401,
    ctrl_ext8::CMD_DIAG_0403,
    ctrl_ext8::CMD_DIAG_0506,
    ctrl_ext8::CMD_DIAG_050E,
    ctrl_ext8::CMD_DIAG_0510,
    ctrl_ext8::CMD_DIAG_0511,
    ctrl_ext8::CMD_DIAG_0515,
    ctrl_ext8::CMD_DIAG_0701,
    ctrl_ext8::CMD_DIAG_0702,
    ctrl_ext8::CMD_DIAG_0703,
    ctrl_ext8::CMD_DIAG_0704,
    ctrl_ext8::CMD_DIAG_1101,
    ctrl_ext8::CMD_DIAG_1102,
    ctrl_ext8::CMD_DIAG_1105,
    ctrl_ext8::CMD_DIAG_1206,
    ctrl_ext8::CMD_DIAG_1700,
    ctrl_ext8::CMD_DIAG_1702,
    ctrl_ext8::CMD_DIAG_1901,
    ctrl_ext8::CMD_DIAG_1902,
    ctrl_ext8::CMD_DIAG_1903,
    ctrl_ext8::CMD_GSYNC_0101,
    ctrl_ext8::CMD_GSYNC_0102,
    ctrl_ext8::CMD_GSYNC_0103,
    ctrl_ext8::CMD_GSYNC_0104,
    ctrl_ext8::CMD_GSYNC_0105,
    ctrl_ext8::CMD_GSYNC_0106,
    ctrl_ext8::CMD_GSYNC_0110,
    ctrl_ext8::CMD_GSYNC_0111,
    ctrl_ext8::CMD_GSYNC_0112,
    ctrl_ext8::CMD_GSYNC_0113,
    ctrl_ext8::CMD_GSYNC_0114,
    ctrl_ext8::CMD_GSYNC_0120,
    ctrl_ext8::CMD_GSYNC_0121,
    ctrl_ext8::CMD_GSYNC_0130,
    ctrl_ext8::CMD_GSYNC_0140,
    ctrl_ext8::CMD_GSYNC_0141,
    ctrl_ext8::CMD_GSYNC_0150,
    ctrl_ext8::CMD_GSYNC_0151,
    ctrl_ext8::CMD_GSYNC_0153,
    ctrl_ext8::CMD_GSYNC_0160,
    ctrl_ext8::CMD_GSYNC_0170,
    ctrl_ext8::CMD_GSYNC_0172,
    ctrl_ext8::CMD_GSYNC_0173,
    ctrl_ext8::CMD_GSYNC_0180,
    ctrl_ext8::CMD_GSYNC_0181,
    ctrl_ext8::CMD_GSYNC_0185,
    ctrl_ext8::CMD_GSYNC_0186,
    ctrl_ext8::CMD_GSYNC_0187,
    ctrl_ext8::CMD_GSYNC_0188,
    ctrl_ext8::CMD_DISP50_0101,
    ctrl_ext8::CMD_DISP50_0102,
    ctrl_ext8::CMD_DISP50_0105,
    ctrl_ext8::CMD_DISP50_0109,
    ctrl_ext8::CMD_DISP50_010B,
    ctrl_ext8::CMD_DISP50_010C,
    ctrl_ext8::CMD_DISP50_010D,
    ctrl_ext8::CMD_DISP50_010E,
    ctrl_ext8::CMD_DISP50_0120,
    ctrl_ext8::CMD_DISP50_020F,
    ctrl_ext8::CMD_DISP50_0404,
    ctrl_ext8::CMD_DISP50_0458,
    ctrl_ext8::CMD_DISP50_0620,
    ctrl_ext8::CMD_DBG_0301,
    ctrl_ext8::CMD_DBG_0302,
    ctrl_ext8::CMD_DBG_0307,
    ctrl_ext8::CMD_DBG_0308,
    ctrl_ext8::CMD_DBG_030B,
    ctrl_ext8::CMD_DBG_030F,
    ctrl_ext8::CMD_DBG_0310,
    ctrl_ext8::CMD_DBG_0313,
    ctrl_ext8::CMD_DBG_0314,
    ctrl_ext8::CMD_DBG_0315,
    ctrl_ext8::CMD_DBG_0316,
    ctrl_ext8::CMD_DBG_0317,
    ctrl_ext8::CMD_DBG_0318,
    ctrl_ext8::CMD_DBG_031A,
    ctrl_ext8::CMD_DBG_031B,
    ctrl_ext8::CMD_DBG_031C,
    ctrl_ext8::CMD_DBG_031D,
    ctrl_ext8::CMD_DBG_031F,
    ctrl_ext8::CMD_DBG_0320,
    ctrl_ext8::CMD_DBG_0321,
    ctrl_ext8::CMD_DBG_0322,
    ctrl_ext8::CMD_DBG_0323,
    ctrl_ext8::CMD_DBG_0324,
    ctrl_ext8::CMD_DBG_0325,
    ctrl_ext8::CMD_DBG_0326,
    ctrl_ext8::CMD_DBG_0327,
    ctrl_ext8::CMD_DBG_0328,
    ctrl_ext8::CMD_DBG_032A,
    ctrl_ext8::CMD_DBG_032B,
    ctrl_ext8::CMD_DBG_0401,
    ctrl_ext8::CMD_DBG_0402,
    ctrl_ext8::CMD_DBG_0403,
    ctrl_ext8::CMD_DBG_0404,
    ctrl_ext8::CMD_DBG_0405,
    ctrl_ext8::CMD_DBG_0407,
    ctrl_ext8::CMD_DBG_0408,
    ctrl_ext8::CMD_DBG_0409,
    ctrl_ext8::CMD_DBG_040A,
    ctrl_ext8::CMD_DBG_040B,
    ctrl_ext8::CMD_DBG_040C,
    ctrl_ext8::CMD_DBG_040D,
    ctrl_ext8::CMD_DBG_040E,
    ctrl_ext8::CMD_DBG_040F,
    ctrl_ext8::CMD_DBG_0410,
    ctrl_ext8::CMD_DBG_0411,
    ctrl_ext8::CMD_DBG_0412,
    ctrl_ext8::CMD_DBG_0413,
    ctrl_ext8::CMD_DBG_0414,
    ctrl_ext8::CMD_DBG_0415,
    ctrl_ext8::CMD_DBG_0416,
    ctrl_ext8::CMD_DBG_0418,
    ctrl_ext8::CMD_DBG_0419,
    ctrl_ext8::CMD_PROF_0101,
    ctrl_ext8::CMD_PROF_0102,
    ctrl_ext8::CMD_PROF_0103,
    ctrl_ext8::CMD_PROF_0104,
    ctrl_ext8::CMD_PROF_0201,
    ctrl_ext8::CMD_PROF_0202,
    ctrl_ext8::CMD_PROF_0203,
    ctrl_ext8::CMD_PROF_0204,
    ctrl_ext8::CMD_PROF_0205,
    ctrl_ext8::CMD_PROF_0206,
    ctrl_ext8::CMD_PROF_0207,
    ctrl_ext8::CMD_PROF_0208,
    ctrl_ext8::CMD_PROF_0209,
    ctrl_ext8::CMD_PROF_0301,
    ctrl_ext8::CMD_PROF_0302,
    ctrl_ext8::CMD_TSG_0102,
    ctrl_ext8::CMD_TSG_0104,
    ctrl_ext8::CMD_TSG_0106,
    ctrl_ext8::CMD_TSG_0107,
    ctrl_ext8::CMD_TSG_0109,
    ctrl_ext8::CMD_TSG_010A,
    ctrl_ext8::CMD_TSG_0110,
    ctrl_ext8::CMD_TSG_0111,
    ctrl_ext8::CMD_TSG_0201,
    ctrl_ext8::CMD_TSG_0202,
    ctrl_ext8::CMD_VGPUCFG_0101,
    ctrl_ext8::CMD_VGPUCFG_0102,
    ctrl_ext8::CMD_VGPUCFG_0103,
    ctrl_ext8::CMD_VGPUCFG_0104,
    ctrl_ext8::CMD_VGPUCFG_0105,
    ctrl_ext8::CMD_VGPUCFG_0106,
    ctrl_ext8::CMD_VGPUCFG_0109,
    ctrl_ext8::CMD_VGPUCFG_0110,
    ctrl_ext8::CMD_VGPUCFG_0111,
    ctrl_ext8::CMD_VGPUCFG_0112,
    ctrl_ext8::CMD_VGPUCFG_0113,
    ctrl_ext8::CMD_VGPUCFG_0114,
    ctrl_ext8::CMD_VGPUCFG_0115,
    ctrl_ext8::CMD_VGPUCFG_0116,
    ctrl_ext8::CMD_VGPUCFG_0117,
    ctrl_ext8::CMD_VGPUCFG_0118,
    ctrl_ext8::CMD_VGPUCFG_0119,
    ctrl_ext8::CMD_VGPUCFG_011A,
    ctrl_ext8::CMD_VGPUCFG_011B,
    ctrl_ext8::CMD_VGPUCFG_011C,
    ctrl_ext8::CMD_VGPUCFG_011D,
    ctrl_ext8::CMD_VGPUCFG_011E,
    ctrl_ext8::CMD_VGPUCFG_011F,
    ctrl_ext8::CMD_VGPUCFG_0120,
    ctrl_ext8::CMD_VGPUCFG_0121,
    ctrl_ext8::CMD_VGPUCFG_0122,
    ctrl_ext8::CMD_VGPUCFG_0124,
    ctrl_ext8::CMD_VGPUHOST_0102,
    ctrl_ext8::CMD_VGPUHOST_0103,
    ctrl_ext8::CMD_VGPUHOST_0104,
    ctrl_ext8::CMD_VGPUHOST_010D,
    ctrl_ext8::CMD_VGPUHOST_0110,
    ctrl_ext8::CMD_VGPUHOST_0111,
    ctrl_ext8::CMD_VGPUHOST_0118,
    ctrl_ext8::CMD_VGPUHOST_0119,
    ctrl_ext8::CMD_VGPUHOST_011A,
    ctrl_ext8::CMD_VGPUHOST_011B,
    ctrl_ext8::CMD_VGPUHOST_011C,
    ctrl_ext8::CMD_VGPUHOST_011F,
    ctrl_ext8::CMD_VGPUHOST_0123,
    ctrl_ext8::CMD_VGPUHOST_0124,
    ctrl_ext8::CMD_VGPUHOST_0126,
    ctrl_ext8::CMD_VGPUHOST_0127,
    ctrl_ext8::CMD_VGPUHOST_0129,
    ctrl_ext8::CMD_VGPUHOST_012A,
    ctrl_ext8::CMD_VGPUHOST_012B,
    ctrl_ext8::CMD_VGPUHOST_012C,
    ctrl_ext8::CMD_VGPUHOST_012D,
    ctrl_ext8::CMD_VGPUHOST_012E,
    ctrl_ext8::CMD_VGPUHOST_012F,
    ctrl_ext8::CMD_VGPUHOST_0130,
    ctrl_ext8::CMD_VGPUHOST_0131,
    ctrl_ext8::CMD_VGPUHOST_0132,
    ctrl_ext8::CMD_VGPUHOST_0133,
    ctrl_ext8::CMD_VGPUHOST_0136,
    ctrl_ext8::CMD_HOSTVGPU_0101,
    ctrl_ext8::CMD_HOSTVGPU_0102,
    ctrl_ext8::CMD_HOSTVGPU_0103,
    ctrl_ext8::CMD_HOSTVGPU_0104,
    ctrl_ext8::CMD_HOSTVGPU_0105,
    ctrl_ext8::CMD_HOSTVGPU_0106,
    ctrl_ext8::CMD_HOSTVGPU_0107,
    ctrl_ext8::CMD_HOSTVGPU_010A,
    ctrl_ext8::CMD_HOSTVGPU_010B,
    ctrl_ext8::CMD_HOSTVGPU_010C,
    ctrl_ext8::CMD_HOSTVGPU_010D,
    ctrl_ext8::CMD_HOSTVGPU_010E,
    memory::CMD_MASTER_ERROR_INTR,
    memory::CMD_MEM_SURFACE_INFO,
    memory::CMD_MEM_PAGE_SIZE,
    ctrl_ext9::CMD_DISP73_0101,
    ctrl_ext9::CMD_DISP73_0102,
    ctrl_ext9::CMD_DISP73_0103,
    ctrl_ext9::CMD_DISP73_0104,
    ctrl_ext9::CMD_DISP73_0105,
    ctrl_ext9::CMD_DISP73_0106,
    ctrl_ext9::CMD_DISP73_0107,
    ctrl_ext9::CMD_DISP73_0108,
    ctrl_ext9::CMD_DISP73_0109,
    ctrl_ext9::CMD_DISP73_010A,
    ctrl_ext9::CMD_DISP73_010B,
    ctrl_ext9::CMD_DISP73_010C,
    ctrl_ext9::CMD_DISP73_010D,
    ctrl_ext9::CMD_DISP73_010F,
    ctrl_ext9::CMD_DISP73_0111,
    ctrl_ext9::CMD_DISP73_0115,
    ctrl_ext9::CMD_DISP73_0116,
    ctrl_ext9::CMD_DISP73_0117,
    ctrl_ext9::CMD_DISP73_0118,
    ctrl_ext9::CMD_DISP73_0119,
    ctrl_ext9::CMD_DISP73_011A,
    ctrl_ext9::CMD_DISP73_011B,
    ctrl_ext9::CMD_DISP73_011C,
    ctrl_ext9::CMD_DISP73_011D,
    ctrl_ext9::CMD_DISP73_011E,
    ctrl_ext9::CMD_DISP73_0120,
    ctrl_ext9::CMD_DISP73_0121,
    ctrl_ext9::CMD_DISP73_0122,
    ctrl_ext9::CMD_DISP73_0125,
    ctrl_ext9::CMD_DISP73_0126,
    ctrl_ext9::CMD_DISP73_0127,
    ctrl_ext9::CMD_DISP73_0128,
    ctrl_ext9::CMD_DISP73_0129,
    ctrl_ext9::CMD_DISP73_012A,
    ctrl_ext9::CMD_DISP73_012B,
    ctrl_ext9::CMD_DISP73_012C,
    ctrl_ext9::CMD_DISP73_012D,
    ctrl_ext9::CMD_DISP73_012E,
    ctrl_ext9::CMD_DISP73_012F,
    ctrl_ext9::CMD_DISP73_0130,
    ctrl_ext9::CMD_DISP73_0131,
    ctrl_ext9::CMD_DISP73_0132,
    ctrl_ext9::CMD_DISP73_0134,
    ctrl_ext9::CMD_DISP73_0135,
    ctrl_ext9::CMD_DISP73_0137,
    ctrl_ext9::CMD_DISP73_0138,
    ctrl_ext9::CMD_DISP73_0139,
    ctrl_ext9::CMD_DISP73_013B,
    ctrl_ext9::CMD_DISP73_013C,
    ctrl_ext9::CMD_DISP73_013D,
    ctrl_ext9::CMD_DISP73_013E,
    ctrl_ext9::CMD_DISP73_013F,
    ctrl_ext9::CMD_DISP73_0140,
    ctrl_ext9::CMD_DISP73_0141,
    ctrl_ext9::CMD_DISP73_0142,
    ctrl_ext9::CMD_DISP73_0143,
    ctrl_ext9::CMD_DISP73_0144,
    ctrl_ext9::CMD_DISP73_0145,
    ctrl_ext9::CMD_DISP73_0146,
    ctrl_ext9::CMD_DISP73_0147,
    ctrl_ext9::CMD_DISP73_0148,
    ctrl_ext9::CMD_DISP73_0149,
    ctrl_ext9::CMD_DISP73_014A,
    ctrl_ext9::CMD_DISP73_014B,
    ctrl_ext9::CMD_DISP73_014C,
    ctrl_ext9::CMD_DISP73_014D,
    ctrl_ext9::CMD_DISP73_0151,
    ctrl_ext9::CMD_DISP73_0152,
    ctrl_ext9::CMD_DISP73_0153,
    ctrl_ext9::CMD_DISP73_0154,
    ctrl_ext9::CMD_DISP73_0155,
    ctrl_ext9::CMD_DISP73_0156,
    ctrl_ext9::CMD_DISP73_0157,
    ctrl_ext9::CMD_DISP73_0159,
    ctrl_ext9::CMD_DISP73_0160,
    ctrl_ext9::CMD_DISP73_0161,
    ctrl_ext9::CMD_DISP73_0211,
    ctrl_ext9::CMD_DISP73_0240,
    ctrl_ext9::CMD_DISP73_0243,
    ctrl_ext9::CMD_DISP73_0245,
    ctrl_ext9::CMD_DISP73_0246,
    ctrl_ext9::CMD_DISP73_0250,
    ctrl_ext9::CMD_DISP73_0260,
    ctrl_ext9::CMD_DISP73_0273,
    ctrl_ext9::CMD_DISP73_0274,
    ctrl_ext9::CMD_DISP73_0275,
    ctrl_ext9::CMD_DISP73_0278,
    ctrl_ext9::CMD_DISP73_0280,
    ctrl_ext9::CMD_DISP73_0281,
    ctrl_ext9::CMD_DISP73_0282,
    ctrl_ext9::CMD_DISP73_0284,
    ctrl_ext9::CMD_DISP73_0285,
    ctrl_ext9::CMD_DISP73_0287,
    ctrl_ext9::CMD_DISP73_0288,
    ctrl_ext9::CMD_DISP73_0289,
    ctrl_ext9::CMD_DISP73_028A,
    ctrl_ext9::CMD_DISP73_028B,
    ctrl_ext9::CMD_DISP73_028D,
    ctrl_ext9::CMD_DISP73_028E,
    ctrl_ext9::CMD_DISP73_028F,
    ctrl_ext9::CMD_DISP73_0290,
    ctrl_ext9::CMD_DISP73_0291,
    ctrl_ext9::CMD_DISP73_0292,
    ctrl_ext9::CMD_DISP73_0293,
    ctrl_ext9::CMD_DISP73_0295,
    ctrl_ext9::CMD_DISP73_0296,
    ctrl_ext9::CMD_DISP73_0297,
    ctrl_ext9::CMD_DISP73_0299,
    ctrl_ext9::CMD_DISP73_029A,
    ctrl_ext9::CMD_DISP73_029B,
    ctrl_ext9::CMD_DISP73_029C,
    ctrl_ext9::CMD_DISP73_029D,
    ctrl_ext9::CMD_DISP73_029E,
    ctrl_ext9::CMD_DISP73_029F,
    ctrl_ext9::CMD_DISP73_02A1,
    ctrl_ext9::CMD_DISP73_02A2,
    ctrl_ext9::CMD_DISP73_02A3,
    ctrl_ext9::CMD_DISP73_02A4,
    ctrl_ext9::CMD_DISP73_02A5,
    ctrl_ext9::CMD_DISP73_02A6,
    ctrl_ext9::CMD_DISP73_02A7,
    ctrl_ext9::CMD_DISP73_02A8,
    ctrl_ext9::CMD_DISP73_02A9,
    ctrl_ext9::CMD_DISP73_02AA,
    ctrl_ext9::CMD_DISP73_02AB,
    ctrl_ext9::CMD_DISP73_02AC,
    ctrl_ext9::CMD_DISP73_02AD,
    ctrl_ext9::CMD_DISP73_02AE,
    ctrl_ext9::CMD_DISP73_02B0,
    ctrl_ext9::CMD_DISP73_02B1,
    ctrl_ext9::CMD_DISP73_0301,
    ctrl_ext9::CMD_DISP73_0401,
    ctrl_ext9::CMD_DISP73_0402,
    ctrl_ext9::CMD_DISP73_0404,
    ctrl_ext9::CMD_DISP73_0460,
    ctrl_ext9::CMD_DISP73_0502,
    ctrl_ext9::CMD_DISP73_1140,
    ctrl_ext9::CMD_DISP73_1141,
    ctrl_ext9::CMD_DISP73_1142,
    ctrl_ext9::CMD_DISP73_1144,
    ctrl_ext9::CMD_DISP73_1146,
    ctrl_ext9::CMD_DISP73_1148,
    ctrl_ext9::CMD_DISP73_114A,
    ctrl_ext9::CMD_DISP73_114B,
    ctrl_ext9::CMD_DISP73_114C,
    ctrl_ext9::CMD_DISP73_114E,
    ctrl_ext9::CMD_DISP73_1150,
    ctrl_ext9::CMD_DISP73_1152,
    ctrl_ext9::CMD_DISP73_1153,
    ctrl_ext9::CMD_DISP73_1154,
    ctrl_ext9::CMD_DISP73_1155,
    ctrl_ext9::CMD_DISP73_1156,
    ctrl_ext9::CMD_DISP73_1157,
    ctrl_ext9::CMD_DISP73_1158,
    ctrl_ext9::CMD_DISP73_1159,
    ctrl_ext9::CMD_DISP73_1160,
    ctrl_ext9::CMD_DISP73_1161,
    ctrl_ext9::CMD_DISP73_1162,
    ctrl_ext9::CMD_DISP73_1163,
    ctrl_ext9::CMD_DISP73_1164,
    ctrl_ext9::CMD_DISP73_1165,
    ctrl_ext9::CMD_DISP73_1166,
    ctrl_ext9::CMD_DISP73_1167,
    ctrl_ext9::CMD_DISP73_1168,
    ctrl_ext9::CMD_DISP73_1169,
    ctrl_ext9::CMD_DISP73_1170,
    ctrl_ext9::CMD_DISP73_1171,
    ctrl_ext9::CMD_DISP73_1172,
    ctrl_ext9::CMD_DISP73_1173,
    ctrl_ext9::CMD_DISP73_1174,
    ctrl_ext9::CMD_DISP73_1175,
    ctrl_ext9::CMD_DISP73_1176,
    ctrl_ext9::CMD_DISP73_1177,
    ctrl_ext9::CMD_DISP73_1178,
    ctrl_ext9::CMD_DISP73_1179,
    ctrl_ext9::CMD_DISP73_117A,
    ctrl_ext9::CMD_DISP73_1180,
    ctrl_ext9::CMD_DISP73_1341,
    ctrl_ext9::CMD_DISP73_1343,
    ctrl_ext9::CMD_DISP73_1345,
    ctrl_ext9::CMD_DISP73_1346,
    ctrl_ext9::CMD_DISP73_1347,
    ctrl_ext9::CMD_DISP73_1348,
    ctrl_ext9::CMD_DISP73_1351,
    ctrl_ext9::CMD_DISP73_1352,
    ctrl_ext9::CMD_DISP73_1354,
    ctrl_ext9::CMD_DISP73_1355,
    ctrl_ext9::CMD_DISP73_1356,
    ctrl_ext9::CMD_DISP73_1359,
    ctrl_ext9::CMD_DISP73_135A,
    ctrl_ext9::CMD_DISP73_135B,
    ctrl_ext9::CMD_DISP73_135C,
    ctrl_ext9::CMD_DISP73_1360,
    ctrl_ext9::CMD_DISP73_1361,
    ctrl_ext9::CMD_DISP73_1362,
    ctrl_ext9::CMD_DISP73_1363,
    ctrl_ext9::CMD_DISP73_1365,
    ctrl_ext9::CMD_DISP73_1366,
    ctrl_ext9::CMD_DISP73_1367,
    ctrl_ext9::CMD_DISP73_1368,
    ctrl_ext9::CMD_DISP73_1369,
    ctrl_ext9::CMD_DISP73_136B,
    ctrl_ext9::CMD_DISP73_136C,
    ctrl_ext9::CMD_DISP73_136D,
    ctrl_ext9::CMD_DISP73_136E,
    ctrl_ext9::CMD_DISP73_136F,
    ctrl_ext9::CMD_DISP73_1370,
    ctrl_ext9::CMD_DISP73_1371,
    ctrl_ext9::CMD_DISP73_1372,
    ctrl_ext9::CMD_DISP73_1373,
    ctrl_ext9::CMD_DISP73_1375,
    ctrl_ext9::CMD_DISP73_1376,
    ctrl_ext9::CMD_DISP73_1377,
    ctrl_ext9::CMD_DISP73_1378,
    ctrl_ext9::CMD_DISP73_1379,
    ctrl_ext9::CMD_DISP73_137A,
    ctrl_ext9::CMD_DISP73_137B,
    ctrl_ext9::CMD_DISP73_137C,
    ctrl_ext9::CMD_DISP73_137D,
    ctrl_ext9::CMD_DISP73_137E,
    ctrl_ext9::CMD_DISP73_137F,
    ctrl_ext9::CMD_DISP73_1380,
    ctrl_ext9::CMD_DISP73_1381,
    ctrl_ext9::CMD_DISP73_1383,
    ctrl_ext9::CMD_DISP73_1384,
    ctrl_ext9::CMD_DISP73_1385,
    ctrl_ext9::CMD_DISP73_1386,
    ctrl_ext9::CMD_DISP73_1387,
    ctrl_ext9::CMD_DISP73_1388,
    ctrl_ext9::CMD_DISP73_1389,
    ctrl_ext9::CMD_DISP73_138A,
    ctrl_ext9::CMD_DISP73_138B,
    ctrl_ext9::CMD_DISP73_138C,
    ctrl_ext9::CMD_DISP73_138D,
    ctrl_ext9::CMD_DISP73_138E,
    ctrl_ext9::CMD_DISP73_1602,
    ctrl_ext9::CMD_DISP73_1606,
    ctrl_ext9::CMD_DISP73_1701,
    ctrl_ext9::CMD_DISP73_1702,
    ctrl_ext9::CMD_DISP73_1703,
    ctrl_ext9::CMD_DISP73_1704,
    ctrl_ext9::CMD_DISP73_1705,
    ctrl_ext9::CMD_DISP73_1707,
    ctrl_ext9::CMD_DISP73_1708,
    ctrl_ext9::CMD_DISP73_1709,
    ctrl_ext9::CMD_DISP73_170A,
    ctrl_ext9::CMD_DISP73_170B,
    ctrl_ext9::CMD_DISP73_170C,
    ctrl_ext10::CMD_CLS_0002_0101,
    ctrl_ext10::CMD_CLS_0002_0102,
    ctrl_ext10::CMD_CLS_0002_0103,
    ctrl_ext10::CMD_CLS_0004_0110,
    ctrl_ext10::CMD_CLS_000F_0101,
    ctrl_ext10::CMD_CLS_000F_0102,
    ctrl_ext10::CMD_CLS_0020_0101,
    ctrl_ext10::CMD_CLS_003E_0102,
    ctrl_ext10::CMD_CLS_003E_0103,
    ctrl_ext10::CMD_CLS_0076_0101,
    ctrl_ext10::CMD_CLS_00DA_0001,
    ctrl_ext10::CMD_CLS_00DA_0002,
    ctrl_ext10::CMD_CLS_00DA_0003,
    ctrl_ext10::CMD_CLS_00DA_0004,
    ctrl_ext10::CMD_CLS_00DA_0005,
    ctrl_ext10::CMD_CLS_00DA_0006,
    ctrl_ext10::CMD_CLS_00DE_0001,
    ctrl_ext10::CMD_CLS_00E0_0101,
    ctrl_ext10::CMD_CLS_00E0_0102,
    ctrl_ext10::CMD_CLS_00E0_0103,
    ctrl_ext10::CMD_CLS_00F1_0001,
    ctrl_ext10::CMD_CLS_00F1_0002,
    ctrl_ext10::CMD_CLS_00F1_0003,
    ctrl_ext10::CMD_CLS_00F8_0101,
    ctrl_ext10::CMD_CLS_00F8_0102,
    ctrl_ext10::CMD_CLS_00F8_0103,
    ctrl_ext10::CMD_CLS_00F8_0104,
    ctrl_ext10::CMD_CLS_00F8_0105,
    ctrl_ext10::CMD_CLS_00F8_0107,
    ctrl_ext10::CMD_CLS_00F9_0101,
    ctrl_ext10::CMD_CLS_00FB_0101,
    ctrl_ext10::CMD_CLS_00FD_0101,
    ctrl_ext10::CMD_CLS_00FD_0102,
    ctrl_ext10::CMD_CLS_00FD_0103,
    ctrl_ext10::CMD_CLS_00FD_0104,
    ctrl_ext10::CMD_CLS_00FD_0105,
    ctrl_ext10::CMD_CLS_00FD_0106,
    ctrl_ext10::CMD_CLS_00FD_0107,
    ctrl_ext10::CMD_CLS_00FE_0101,
    ctrl_ext10::CMD_CLS_00FE_0102,
    ctrl_ext10::CMD_CLS_0100_0101,
    ctrl_ext10::CMD_CLS_0100_0102,
    ctrl_ext10::CMD_CLS_0100_0103,
    ctrl_ext10::CMD_CLS_0100_0104,
    ctrl_ext10::CMD_CLS_0100_0105,
    ctrl_ext10::CMD_CLS_0100_0106,
    ctrl_ext10::CMD_CLS_0100_0107,
    ctrl_ext10::CMD_CLS_0100_0108,
    ctrl_ext10::CMD_CLS_0100_0109,
    ctrl_ext10::CMD_CLS_0100_010A,
    ctrl_ext10::CMD_CLS_2082_0003,
    ctrl_ext10::CMD_CLS_2082_0101,
    ctrl_ext10::CMD_CLS_2082_0102,
    ctrl_ext10::CMD_CLS_402C_0101,
    ctrl_ext10::CMD_CLS_402C_0102,
    ctrl_ext10::CMD_CLS_402C_0103,
    ctrl_ext10::CMD_CLS_402C_0104,
    ctrl_ext10::CMD_CLS_402C_0105,
    ctrl_ext10::CMD_CLS_503C_0106,
    ctrl_ext10::CMD_CLS_506F_0105,
    ctrl_ext10::CMD_CLS_506F_0106,
    ctrl_ext10::CMD_CLS_5080_0101,
    ctrl_ext10::CMD_CLS_5080_0102,
    ctrl_ext10::CMD_CLS_5080_0103,
    ctrl_ext10::CMD_CLS_5080_0104,
    ctrl_ext10::CMD_CLS_85B6_0110,
    ctrl_ext10::CMD_CLS_9010_0101,
    ctrl_ext10::CMD_CLS_9067_0102,
    ctrl_ext10::CMD_CLS_9067_0201,
    ctrl_ext10::CMD_CLS_9067_0202,
    ctrl_ext10::CMD_CLS_906F_0102,
    ctrl_ext10::CMD_CLS_906F_0105,
    ctrl_ext10::CMD_CLS_906F_0106,
    ctrl_ext10::CMD_CLS_9072_0101,
    ctrl_ext10::CMD_CLS_9074_0101,
    ctrl_ext10::CMD_CLS_9074_0102,
    ctrl_ext10::CMD_CLS_9074_0103,
    ctrl_ext10::CMD_CLS_907F_0101,
    ctrl_ext10::CMD_CLS_907F_0102,
    ctrl_ext10::CMD_CLS_907F_0104,
    ctrl_ext10::CMD_CLS_907F_0105,
    ctrl_ext10::CMD_CLS_9096_0101,
    ctrl_ext10::CMD_CLS_9096_0102,
    ctrl_ext10::CMD_CLS_9096_0103,
    ctrl_ext10::CMD_CLS_9096_0104,
    ctrl_ext10::CMD_CLS_9096_0105,
    ctrl_ext10::CMD_CLS_9096_0106,
    ctrl_ext10::CMD_CLS_9096_0107,
    ctrl_ext10::CMD_CLS_90CD_0101,
    ctrl_ext10::CMD_CLS_90CD_0102,
    ctrl_ext10::CMD_CLS_90CD_0104,
    ctrl_ext10::CMD_CLS_90CD_0105,
    ctrl_ext10::CMD_CLS_90E0_0101,
    ctrl_ext10::CMD_CLS_90E0_0102,
    ctrl_ext10::CMD_CLS_90E0_0103,
    ctrl_ext10::CMD_CLS_90E1_0101,
    ctrl_ext10::CMD_CLS_90E1_0102,
    ctrl_ext10::CMD_CLS_90E1_0105,
    ctrl_ext10::CMD_CLS_90E1_0106,
    ctrl_ext10::CMD_CLS_90E1_0107,
    ctrl_ext10::CMD_CLS_90E1_0108,
    ctrl_ext10::CMD_CLS_90E6_0102,
    ctrl_ext10::CMD_CLS_90E7_0119,
    ctrl_ext10::CMD_CLS_90E7_C119,
    ctrl_ext10::CMD_CLS_90E8_0102,
    ctrl_ext10::CMD_CLS_90E8_0103,
    ctrl_ext10::CMD_CLS_90EC_0101,
    ctrl_ext10::CMD_CLS_90EC_0102,
    ctrl_ext10::CMD_CLS_90F1_0101,
    ctrl_ext10::CMD_CLS_90F1_0102,
    ctrl_ext10::CMD_CLS_90F1_0103,
    ctrl_ext10::CMD_CLS_90F1_0104,
    ctrl_ext10::CMD_CLS_90F1_0106,
    ctrl_ext10::CMD_CLS_90F1_0107,
    ctrl_ext10::CMD_CLS_A06F_0103,
    ctrl_ext10::CMD_CLS_A06F_0104,
    ctrl_ext10::CMD_CLS_A06F_0108,
    ctrl_ext10::CMD_CLS_A06F_0109,
    ctrl_ext10::CMD_CLS_A06F_0111,
    ctrl_ext10::CMD_CLS_A06F_0112,
    ctrl_ext10::CMD_CLS_A06F_0113,
    ctrl_ext10::CMD_CLS_A06F_0301,
    ctrl_ext10::CMD_CLS_A06F_0303,
    ctrl_ext10::CMD_CLS_A080_0103,
    ctrl_ext10::CMD_CLS_A080_0104,
    ctrl_ext10::CMD_CLS_A080_0301,
    ctrl_ext10::CMD_CLS_A080_0302,
    ctrl_ext10::CMD_CLS_A083_0101,
    ctrl_ext10::CMD_CLS_A083_0102,
    ctrl_ext10::CMD_CLS_A083_0103,
    ctrl_ext10::CMD_CLS_A083_0104,
    ctrl_ext10::CMD_CLS_A083_0105,
    ctrl_ext10::CMD_CLS_A083_0106,
    ctrl_ext10::CMD_CLS_A0BC_0101,
    ctrl_ext10::CMD_CLS_A0BC_0102,
    ctrl_ext10::CMD_CLS_A0BD_0101,
    ctrl_ext10::CMD_CLS_A0E0_0102,
    ctrl_ext10::CMD_CLS_A0E0_0105,
    ctrl_ext10::CMD_CLS_A0E0_0106,
    ctrl_ext10::CMD_CLS_A0E0_0107,
    ctrl_ext10::CMD_CLS_A0E0_0108,
    ctrl_ext10::CMD_CLS_A0E0_0109,
    ctrl_ext10::CMD_CLS_A0E1_0101,
    ctrl_ext10::CMD_CLS_A0E1_0103,
    ctrl_ext10::CMD_CLS_A0E1_0104,
    ctrl_ext10::CMD_CLS_A0E1_0105,
    ctrl_ext10::CMD_CLS_A0E1_0106,
    ctrl_ext10::CMD_CLS_A0E1_0108,
    ctrl_ext10::CMD_CLS_A0E1_0109,
    ctrl_ext10::CMD_CLS_A0E1_010A,
    ctrl_ext10::CMD_CLS_A0E1_010B,
    ctrl_ext10::CMD_CLS_A0E1_010C,
    ctrl_ext10::CMD_CLS_A0E1_0110,
    ctrl_ext10::CMD_CLS_B069_0105,
    ctrl_ext10::CMD_CLS_B069_0106,
    ctrl_ext10::CMD_CLS_B06F_010B,
    ctrl_ext10::CMD_CLS_B06F_010C,
    ctrl_ext10::CMD_CLS_B06F_010D,
    ctrl_ext10::CMD_CLS_B06F_010E,
    ctrl_ext10::CMD_CLS_B06F_010F,
    ctrl_ext10::CMD_CLS_B06F_0110,
    ctrl_ext10::CMD_CLS_B06F_0111,
    ctrl_ext10::CMD_CLS_B06F_0112,
    ctrl_ext10::CMD_CLS_C0E0_0101,
    ctrl_ext10::CMD_CLS_C0E0_0102,
    ctrl_ext10::CMD_CLS_C0E0_0103,
    ctrl_ext10::CMD_CLS_C0E1_0101,
    ctrl_ext10::CMD_CLS_C0E1_0103,
    ctrl_ext10::CMD_CLS_C0E1_0104,
    ctrl_ext10::CMD_CLS_C0E1_0105,
    ctrl_ext10::CMD_CLS_C0E1_0106,
    ctrl_ext10::CMD_CLS_C0E1_0108,
    ctrl_ext10::CMD_CLS_C0E1_0109,
    ctrl_ext10::CMD_CLS_C0E1_010A,
    ctrl_ext10::CMD_CLS_C0E1_010B,
    ctrl_ext10::CMD_CLS_C0E1_010C,
    ctrl_ext10::CMD_CLS_C365_0101,
    ctrl_ext10::CMD_CLS_C365_0102,
    ctrl_ext10::CMD_CLS_C365_0103,
    ctrl_ext10::CMD_CLS_C365_0104,
    ctrl_ext10::CMD_CLS_C365_0105,
    ctrl_ext10::CMD_CLS_C365_0106,
    ctrl_ext10::CMD_CLS_C365_0107,
    ctrl_ext10::CMD_CLS_C365_0108,
    ctrl_ext10::CMD_CLS_C365_0109,
    ctrl_ext10::CMD_CLS_C365_010B,
    ctrl_ext10::CMD_CLS_C369_0101,
    ctrl_ext10::CMD_CLS_C369_0102,
    ctrl_ext10::CMD_CLS_C369_0103,
    ctrl_ext10::CMD_CLS_C369_0104,
    ctrl_ext10::CMD_CLS_C36F_0109,
    ctrl_ext10::CMD_CLS_C36F_010A,
    ctrl_ext10::CMD_CLS_C36F_0301,
    ctrl_ext10::CMD_CLS_C370_0101,
    ctrl_ext10::CMD_CLS_C370_0102,
    ctrl_ext10::CMD_CLS_C370_0103,
    ctrl_ext10::CMD_CLS_C370_0104,
    ctrl_ext10::CMD_CLS_C370_0105,
    ctrl_ext10::CMD_CLS_C370_0201,
    ctrl_ext10::CMD_CLS_C370_0202,
    ctrl_ext10::CMD_CLS_C370_0602,
    ctrl_ext10::CMD_CLS_C370_0901,
    ctrl_ext10::CMD_CLS_C372_0101,
    ctrl_ext10::CMD_CLS_C372_0102,
    ctrl_ext10::CMD_CLS_C372_0103,
    ctrl_ext10::CMD_CLS_C372_0104,
    ctrl_ext10::CMD_CLS_C3E1_0106,
    ctrl_ext10::CMD_CLS_C56F_010B,
    ctrl_ext10::CMD_CLS_C56F_010C,
    ctrl_ext10::CMD_CLS_C56F_010D,
    ctrl_ext10::CMD_CLS_C56F_010E,
    ctrl_ext10::CMD_CLS_C637_0101,
    ctrl_ext10::CMD_CLS_C637_0102,
    ctrl_ext10::CMD_CLS_C637_0103,
    ctrl_ext10::CMD_CLS_C637_0104,
    ctrl_ext10::CMD_CLS_C637_0105,
    ctrl_ext10::CMD_CLS_C637_0106,
    ctrl_ext10::CMD_CLS_C637_01A9,
    ctrl_ext10::CMD_CLS_C637_01AA,
    ctrl_ext10::CMD_CLS_C638_0101,
    ctrl_ext10::CMD_CLS_C763_0103,
    ctrl_ext10::CMD_CLS_CB33_0104,
    ctrl_ext10::CMD_CLS_CB33_0105,
    ctrl_ext10::CMD_CLS_CB33_0106,
    ctrl_ext10::CMD_CLS_CB33_0107,
    ctrl_ext10::CMD_CLS_CB33_0109,
    ctrl_ext10::CMD_CLS_CB33_010A,
    ctrl_ext10::CMD_CLS_CB33_010B,
    ctrl_ext10::CMD_CLS_CB33_010C,
    ctrl_ext10::CMD_CLS_CBCA_0101,
    ctrl_ext10::CMD_CLS_CBCA_0102,
    ctrl_ext10::CMD_CLS_CBCA_0103,
    ctrl_ext10::CMD_CLS_CBCA_0104,
    ctrl_ext10::CMD_CLS_CBCB_0101,
    ctrl_ext10::CMD_CLS_CBCB_0102,
];

/// Workload commands on client, device, subdevice and BinaryApi objects without a body.
/// All 22 previously unavailable workload commands are now implemented.
pub static UNAVAILABLE: [(u32, u32, &str); 0] = [];

/// Number of byte entries behind 0x20808159 (GPU+0x6d66..=GPU+0x6d8e).
pub const BYTE_TABLE_ENTRIES: usize = 0x29;
/// `NV2080_MAX_SUBDEVICES`: the subdevice constructor refuses larger instance numbers.
pub const MAX_SUBDEVICES: u32 = 8;
pub const MAX_DEVICE_INSTANCE: u32 = 0x1f;

const DEVICE_FLAG_RETRY_PTE_ALLOC_IN_SYS: u32 = 0x4;
const DEVICE_FLAG_VASPACE_SIZE: u32 = 0x8;
const DEVICE_FLAG_RESTRICT_RANGE: u32 = 0x800;
const DEVICE_FLAG_2000: u32 = 0x2000;
const DEVICE_FLAG_4000: u32 = 0x4000;

/// PCI BAR physical bases and sizes captured at probe time for `0x20801803`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PciBars {
    pub bar0: u64,
    pub bar0_size: u64,
    pub bar1: u64,
    pub bar1_size: u64,
    pub bar2: u64,
    pub bar2_size: u64,
}

/// Active GPC and per-GPC TPC masks derived from GV100 PTOP (`0x22430`, `0x22434`) and
/// FUSE (`0x21c1c`, `0x21c38 + 4*gpc`) registers read at device open.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GrFloorsweeping {
    pub gpc_mask: u32,
    pub tpc_masks: [u32; 8],
}

impl GrFloorsweeping {
    pub fn from_registers(words: &[u32; 9]) -> Self {
        let num_gpcs = (words[0] & 0x1f).min(6);
        let tpcs_per_gpc = (words[1] & 0x1f).min(31);
        let full_gpc = if num_gpcs == 0 {
            0
        } else {
            (1u32 << num_gpcs) - 1
        };
        let gpc_mask = full_gpc & !words[2];
        let full_tpc = if tpcs_per_gpc == 0 {
            0
        } else {
            (1u32 << tpcs_per_gpc) - 1
        };
        let mut tpc_masks = [0u32; 8];
        let mut logical = 0usize;
        for phys in 0..(num_gpcs as usize) {
            if gpc_mask & (1u32 << phys) != 0 {
                tpc_masks[logical] = full_tpc & !words[3 + phys];
                logical += 1;
            }
        }
        Self {
            gpc_mask,
            tpc_masks,
        }
    }

    /// TPC mask for a PHYSICAL GPC id, as the stock non-MIG path (`_nv041177rm`) reads it.
    /// `tpc_masks` is packed by logical index, so count the active GPCs below `phys`.
    /// A fused or out-of-range GPC gives 0.
    pub fn tpc_mask_of_physical_gpc(&self, phys: u32) -> u32 {
        if phys >= 32 || self.gpc_mask & (1u32 << phys) == 0 {
            return 0;
        }
        let logical = (self.gpc_mask & ((1u32 << phys) - 1)).count_ones() as usize;
        self.tpc_masks.get(logical).copied().unwrap_or(0)
    }
}

/// Board-specific framebuffer topology populated from GSP-RM or hardware discovery.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FbTopology {
    pub bus_width: u32,
    pub ram_type: u32,
    pub fbp_count: u32,
    pub fbp_mask: u32,
    pub ltc_count: u32,
    pub ltc_mask: u32,
    pub lts_count: u32,
    pub l2_size: u32,
    pub bank_swizzle_alignment: Option<u32>,
}

/// Hardware framebuffer, L2 cache, and DRAM bus geometry for pre-GSP GPUs
/// (`NV2080_CTRL_CMD_FB_GET_INFO_V2` indices `0xb`, `0xd`, `0x19`, `0x1a`, `0x1b`, `0x22`, `0x23`),
/// matching 580.178.04 (`_nv044749rm`, `_nv044750rm`, `_nv044759rm`, `_nv044799rm`, `_nv044800rm`,
/// `_nv044940rm`, `_nv044942rm`, `_nv044963rm`, `_nv044964rm`, `_nv045280rm`, `_nv045286rm`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FbGeometry {
    /// `NV2080_CTRL_FB_INFO_INDEX_BUS_WIDTH` (`0xb`), in bits.
    pub bus_width: u32,
    /// `NV2080_CTRL_FB_INFO_INDEX_RAM_TYPE` (`0xd`, `NV2080_CTRL_FB_INFO_RAM_TYPE_*`).
    pub ram_type: u32,
    /// `NV2080_CTRL_FB_INFO_INDEX_FBP_COUNT` (`0x19`).
    pub fbp_count: u32,
    /// `NV2080_CTRL_FB_INFO_INDEX_FBP_MASK` (`0x1a`).
    pub fbp_mask: u32,
    /// `NV2080_CTRL_FB_INFO_INDEX_L2CACHE_SIZE` (`0x1b`), in bytes.
    pub l2_cache_bytes: u32,
    /// `NV2080_CTRL_FB_INFO_INDEX_LTC_COUNT` (`0x22`).
    pub ltc_count: u32,
    /// `NV2080_CTRL_FB_INFO_INDEX_LTS_COUNT` (`0x23`).
    pub lts_count: u32,
}

impl FbGeometry {
    /// BAR0 registers required by [`Self::from_registers`].
    pub const REGISTERS: [u32; 11] = [
        0x0002_2438, // [0] NV_PTOP_SCAL_NUM_FBPS
        0x0002_243c, // [1] NV_PTOP_SCAL_NUM_FBPAS
        0x0002_1d38, // [2] NV_FUSE_STATUS_OPT_FBP
        0x0002_1c14, // [3] NV_FUSE_STATUS_OPT_FBIO
        0x0002_1c00, // [4] NV_FUSE_STATUS_OPT_HALF_FBPA
        0x0012_006c, // [5] NV_PPRIV_MASTER_RING_ENUMERATE_RESULTS_L2 (active LTC count)
        0x0017_e480, // [6] NV_PLTCG_LTCS_LTSS_CBC_PARAM (slices/LTC in [31:28])
        0x0014_058c, // [7] NV_PLTCG_LTC0_LTS0_TSTG_INFO_1 (Pascal/Volta unicast)
        0x0017_e58c, // [8] NV_PLTCG_LTCS_LTSS_TSTG_INFO_1 (Pascal/Volta broadcast fallback)
        0x009a_0590, // [9] NV_PFB_FBPA_FBIO_BROADCAST (Pascal/Volta, _nv045584rm)
        0x0010_f590, // [10] NV_PFB_FBPA_FBIO_BROADCAST (Maxwell, _nv045583rm)
    ];

    /// Fallback GV100 (Tesla V100 HBM2) geometry used when hardware registers have not been read.
    pub const fn gv100_default() -> Self {
        Self {
            bus_width: 0x1000,
            ram_type: 0x0f,
            fbp_count: 8,
            fbp_mask: 0xff,
            l2_cache_bytes: 0x60_0000,
            ltc_count: 0x10,
            lts_count: 0x40,
        }
    }

    /// Decodes live pre-GSP framebuffer, L2, and bus-width geometry from [`Self::REGISTERS`].
    /// Returns `None` if any required register reads as a PRI error (`0xbadxxxxx` / `0xffffffff`)
    /// or zero (e.g. before cold-POST Devinit completes).
    pub fn from_registers(boot0: u32, words: &[u32; Self::REGISTERS.len()]) -> Option<Self> {
        let valid = |v: u32| (v >> 20) != 0xbad && v != u32::MAX;
        let arch = (((boot0 >> 3) & 0x20) | ((boot0 >> 24) & 0x1f)) << 4;
        if !matches!(arch, 0x110 | 0x120 | 0x130 | 0x140) {
            return None;
        }
        if !valid(words[0]) || !valid(words[1]) || !valid(words[2]) || !valid(words[3]) {
            return None;
        }
        let num_fbps = words[0] & 0x1f;
        let num_fbpas = words[1] & 0x1f;
        if num_fbps == 0 || num_fbps > 16 || num_fbpas == 0 || num_fbpas > 31 {
            return None;
        }
        let fbp_mask = (!words[2]) & ((1u32 << num_fbps) - 1);
        let fbp_count = fbp_mask.count_ones();
        if fbp_count == 0 {
            return None;
        }
        let fbio_mask = (!words[3]) & ((1u32 << num_fbpas) - 1);
        if fbio_mask == 0 {
            return None;
        }
        if !valid(words[4]) {
            return None;
        }
        let opt_half_fbpa = words[4];
        let mut active_subpartitions = 0u32;
        for i in 0..num_fbpas {
            if (fbio_mask & (1u32 << i)) != 0 {
                let is_half = ((opt_half_fbpa >> i) & 1) != 0;
                active_subpartitions += if is_half { 1 } else { 2 };
            }
        }
        let fbio_bc = if matches!(arch, 0x110 | 0x120) {
            words[10]
        } else {
            words[9]
        };
        if !valid(fbio_bc) {
            return None;
        }
        let ram_type =
            crate::gpu::gddr5x_timings::DramType::from_fbio_ddr_mode((fbio_bc & 0x0f) as u8)
                .nv2080_ram_type();
        // A zero or unknown DDR_MODE (e.g. before cold-POST Devinit completes) is rejected
        // first, on every chip.
        if ram_type == 0 {
            return None;
        }
        // GP100 (arch 0x130, impl 0) is HBM2 on every board, but its FBIO broadcast reads
        // DDR_MODE 0xb (0x9a0590 = 0xd0b on two Tesla P100 PCIe 16 GB), which the table above
        // maps to HBM1; 580.178.04 answers NV2080_CTRL_FB_INFO_RAM_TYPE_HBM2 (0xf) there.
        let ram_type = if arch == 0x130 && ((boot0 >> 20) & 0xf) == 0 {
            0x0f
        } else {
            ram_type
        };
        // `_nv044799rm` / `_nv044800rm`: HBM1 (0xe) / HBM2 (0xf) = 128 bits per subpartition;
        // GDDR5 / GDDR5X / SDDR3 / etc. = 32 bits per subpartition.
        let bus_width = if ram_type == 0x0e || ram_type == 0x0f {
            active_subpartitions.saturating_mul(128)
        } else {
            active_subpartitions.saturating_mul(32)
        };
        if !valid(words[5]) {
            return None;
        }
        let ltc_count = words[5] & 0x1f;
        if ltc_count == 0 {
            return None;
        }
        let (lts_count, l2_cache_bytes) = if arch == 0x110 {
            // GM10x Maxwell 1 (`_nv044940rm` + `_nv044963rm`): 16 ways * 128 sets * 128 B = 256 KiB/slice.
            let slices_per_ltc = if valid(words[6]) && (words[6] >> 28) != 0 {
                words[6] >> 28
            } else {
                4
            };
            let lts = ltc_count.saturating_mul(slices_per_ltc);
            (lts, lts.saturating_mul(256 * 1024))
        } else if arch == 0x120 {
            // GM20x Maxwell 2 (`_nv044940rm` + `_nv044964rm`): 16 ways * 64 sets * 128 B = 128 KiB/slice.
            let slices_per_ltc = if valid(words[6]) && (words[6] >> 28) != 0 {
                words[6] >> 28
            } else {
                4
            };
            let lts = ltc_count.saturating_mul(slices_per_ltc);
            (lts, lts.saturating_mul(128 * 1024))
        } else {
            // Pascal / Volta (`_nv044942rm`): `TSTG_INFO_1` [20:16] = slices/LTC, [15:0] = KiB/slice.
            let tstg1_ok = |v: u32| valid(v) && (v & 0xffff) != 0 && ((v >> 16) & 0x1f) != 0;
            let tstg1 = if tstg1_ok(words[7]) {
                words[7]
            } else if tstg1_ok(words[8]) {
                words[8]
            } else {
                return None;
            };
            let slices_per_ltc = (tstg1 >> 16) & 0x1f;
            let slice_size_kb = tstg1 & 0xffff;
            let lts = ltc_count.saturating_mul(slices_per_ltc);
            (lts, lts.saturating_mul(slice_size_kb).saturating_mul(1024))
        };
        if lts_count == 0 || l2_cache_bytes == 0 {
            return None;
        }
        Some(Self {
            bus_width,
            ram_type,
            fbp_count,
            fbp_mask,
            l2_cache_bytes,
            ltc_count,
            lts_count,
        })
    }
}

/// What the original's probe and attach leave in the GPU object for the commands above.
/// The register-derived fields are named with the routine that fills them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GpuFacts {
    /// GPU+0xde0: PMC_BOOT_0 (BAR0 0x0), read by the attach.
    pub boot0: u32,
    /// GPU+0xcec: PCI device and vendor id, `_nv030601rm` from BAR0 0x88000.
    pub pci_device_id: u32,
    /// GPU+0xcf4: PCI subsystem and subsystem vendor id, from BAR0 0x8802c.
    pub pci_subsystem_id: u32,
    /// GPU+0xcf8: PCI revision, low byte of BAR0 0x88008.
    pub pci_revision: u32,
    /// PCI class code (base class, sub class, programming interface; config dword 8 >> 8) as the
    /// PCI probe saw it. 0 until the probe supplies it.
    pub pci_class: u32,
    /// BAR0 0x1373a0 and 0x21c04 as the attach-time fuse query of the display engines read
    /// them; `None` while the driver has not read them from the GPU.
    pub display_fuse: Option<DisplayFuse>,
    /// Whether the missing-engine sweep of PreInit has been applied to the class database.
    pub swept: bool,
    /// The copy-engine topology (`providers::kernel_ce`).
    pub ce: CeState,
    /// GP104 copy engines discovered from the live P4 FIFO table.
    pub gp104_topology: Option<kernel_ce::Gp104Topology>,
    /// The framebuffer range the physical memory allocator manages, once the memory
    /// manager's heap exists (`rmapi::memory`); `None` leaves video memory unavailable.
    pub video: Option<VideoRegion>,
    /// Effective total framebuffer size in bytes after any `vram_limit_mb` / `vram_limit_mb_map`
    /// clamp (0 if not explicitly supplied, falling back to `video` + 512 MiB).
    pub vram_total_bytes: u64,
    /// PCI BAR bases and sizes from probe (`0x20801803`).
    pub bars: Option<PciBars>,
    /// Board-specific FB topology from GSP-RM or hardware registers (`0x20801303`).
    pub fb_topology: Option<FbTopology>,
    /// GV100 GPC/TPC floorsweeping masks read at attach (`0x2080122a`, `0x2080122b`, `0x20803801`).
    pub gr_fs: Option<GrFloorsweeping>,
    /// The loaded GV100 runtime has published KernelGraphics static information.
    pub gv100_gr_static_info_loaded: bool,
    /// Pre-GSP framebuffer, L2 cache, and DRAM bus geometry read from BAR0 (`0x20801301`/`0x20801303`).
    pub fb_geo: Option<FbGeometry>,
    /// Hardware FBPA/L2 ECC enabled state from `0x9a050c` bit 0 (`NV_PFB_FBPA_ECC_CONTROL`).
    pub ecc_enabled: bool,
    /// Active GV100 NVLink link bitmask from `NV_PNVL_LINK_STATE` (`0xa10000 + 0x8000 * i`,
    /// bits `[7:0] == 3` ACTIVE). 0 on single-GPU VFIO / PCIe; 0x3f on 8-GPU SXM2 NVLink.
    pub active_nvlink_mask: u32,
    /// Per-link live GV100 NVLink 2.0 topology (`active`, `remote_gpu_id`, `remote_link`).
    pub nvlink_links: [crate::gpu::nvlink::NvlinkLiveLinkInfo; 6],
    /// GPU core temperature in whole degrees Celsius, 0 when unknown
    /// (`thermal_power::die_temperature_celsius`).
    pub temp_celsius: i32,
    /// `gpu+0x915` (GPU initialized / attached on hardware, used by `0x208001b2` `_nv057839rm`).
    pub gpu_initialized: bool,
    /// Hardware SHA-1 GPU UUID computed from `0x2125c..0x21274` + `0x0` + `0xa00` (`_nv048788rm`)
    /// or populated from GSP-RM static config.
    pub uuid: [u8; 16],
    /// Marketing GPU name populated from GSP-RM static config (NUL-terminated ASCII).
    pub gpu_name: [u8; 64],
    /// Tesla P100 PCIe 16 GB (10de:15f8) only: the InfoROM read out of its flash file system
    /// (`gpu::gp100_inforom`) by the Maxwell/Pascal activation; `None` elsewhere or when no
    /// file system was found, which keeps the InfoROM answers of every other GPU. The object
    /// lives in a per-GPU static of the kernel crate; the facts only hold the reference.
    pub gp100_inforom: Option<&'static crate::gpu::gp100_inforom::Gp100InfoRom>,
    /// Live VBIOS revision from PROM BIT `'B'` (`BIOSDATA`) token (e.g. `0x8800_8000` + `0x01`).
    pub bios_version: u32,
    pub bios_oem_version: u8,
    /// Per-board P0 / Boost clock ratings parsed from PROM VBIOS (`BIT 'C'` + `BIT 'P'`).
    pub vbios_clocks: Option<crate::rmapi::nvml_ctrl::VbiosP0Clocks>,
    /// The VBIOS PERF TEST SPEC record (`nvml_ctrl::read_prom_perf_test_spec`) that
    /// `0x2080a034` returns; `None` keeps the zero fields.
    pub perf_test_spec: Option<crate::rmapi::nvml_ctrl::PerfTestSpec>,
    /// The VBIOS ECC gate (OBJVBIOS+0x2c2 / +0x53c bit 0 in 580.178.04): `Some(bit)` from
    /// PROM BIT `'i'` v2 data byte `0x43` (`nvml_ctrl::read_prom_vbios_ecc_capable`), `None`
    /// where stock leaves the gate unset or it was not read. `Some(false)` makes
    /// `0x2080012f` answer `NV_ERR_NOT_SUPPORTED`. Only the Maxwell/Pascal activation path
    /// reads it; GV100 keeps `None` (the prior reply) although stock parses the same BIT
    /// `'i'` token there and GV100's MemorySystem ECC init (`_nv044618rm`) checks the same gate.
    pub vbios_ecc_capable: Option<bool>,
    /// Tesla P100 PCIe 16 GB (10de:15f8) only: the GPU PDI from BAR0 0x21344/0x21358
    /// (`gp100_pdi_from_fuses`), read by the Maxwell/Pascal activation. `None` elsewhere or
    /// when not read, which keeps the UUID-derived PDI of `0x20800102`.
    pub gp100_pdi: Option<u64>,
    /// Tesla P100 PCIe 16 GB (10de:15f8) only: the chip SKU from the VBIOS (BIT `'i'` data +
    /// 0x30, `nvml_ctrl::read_prom_chip_sku`), NUL-terminated; all zero while unknown.
    pub vbios_chip_sku: [u8; 4],
    /// Live clock frequencies (kHz), GPU utilization (%), and board power (mW) refreshed at 1 Hz.
    pub live_gpc_khz: u32,
    pub live_xbar_khz: u32,
    pub live_sys_khz: u32,
    pub live_nvd_khz: u32,
    pub live_mclk_khz: u32,
    /// True once `live_mclk_khz` has been populated from live hardware telemetry rather than
    /// the `GpuFacts::new` architecture seed.
    pub live_mclk_observed: bool,
    /// True while the idle P-state governor is holding a P8 low-power state (`<= 555 MHz`).
    pub live_pstate_low_power: bool,
    pub live_power_mw: u32,
    pub power_limit_mw: u32,
    /// User-configured GV100 GPC locked clock range (`0x2080e0af`, `nvidia-smi -lgc` / `-rgc`).
    pub locked_gpc_range: crate::gpu::gv100_p0_boost::LockedGpcRange,
    /// Board power policy envelope `(min, default, max)` parsed from VBIOS `PWR_POLICY`
    /// (BIT `'P'` slot `0x2c`, `tgpPolicyIdx`), when available; overrides the static
    /// PCI-ID fallback in `nvml_ctrl::pwr_limits_for_board`.
    pub vbios_pwr_limits: Option<crate::rmapi::nvml_ctrl::PwrLimits>,
    /// VBIOS-discovered TI INA3221 board power monitor coordinates (`BIT 'P'` `+0x28` + DCB),
    /// used for live pre-GSP board power telemetry.
    pub vbios_ina3221: Option<crate::rmapi::nvml_ctrl::VbiosIna3221>,
    pub live_gpu_util_pct: u32,
    pub live_mem_util_pct: u32,
    pub live_volt_uv: u32,
    /// VBIOS Voltage Device Table 5.0 PWM regulator parameters (`BIT 'P'` slot `0x0c`),
    /// used on pre-GSP GPUs to compute live core voltage from `NV_THERM_VID0_PWM`/`VID1_PWM`.
    pub vbios_volt_pwm: Option<crate::rmapi::nvml_ctrl::VbiosVoltPwmV50>,
    /// Live shared thermal fan PWM duty (`NV_THERM_PWM0`/`PWM1` `0x200d8`/`0x200dc`)
    /// encoded as `UFXP16_16` in `0..=0x10000`, or `None` when inactive/headless.
    pub live_fan_pwm_fxp16: Option<u32>,
    /// Live BAR0 GV100 FBPA DRAM ECC counters refreshed at 1 Hz (volatile deltas since
    /// module load, baselined on first snapshot so sticky hardware latches clear on reload).
    pub live_ecc_dram_sbe: u64,
    pub live_ecc_dram_dbe: u64,
    pub live_ecc_per_fbpa_sbe: [u16; 16],
    pub live_ecc_per_fbpa_dbe: [u16; 16],
    pub live_ecc_baseline_set: bool,
    pub live_ecc_base_sbe: [u16; 16],
    pub live_ecc_base_dbe: [u16; 16],
    /// Live PCIe Link Capabilities & Link Control/Status read from PCIe config space
    /// for pre-GSP GPUs (`0x2080_1802` / `0x2080_1823`). `None` falls back to static defaults.
    pub pcie_link_caps: Option<crate::gpu::cpu_rm_info::LinkCaps>,
    pub props: GpuProps,
    /// `PDB_PROP_GPU_PRIMARY_DEVICE` (the BOOT_MASTER bit of `NV0000_CTRL_GPU_ID_INFO`): the boot VGA device or
    /// the GPU of a firmware framebuffer console, as the PCI adapter found it.
    pub primary_device: bool,
    /// `PDB_PROP_GPU_IS_MOBILE` (GPU+0x94c, the MOBILE bit of `NV0000_CTRL_GPU_ID_INFO`): `bIsMobile` of the GSP-RM
    /// static config (`kgspInitRm`).
    pub mobile: bool,
}

/// What is known of the copy-engine class update of KernelCE StateLoad.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CeState {
    /// The load has not run: every constructed copy engine still owns its classes.
    NotLoaded,
    /// The load is taken as done but the PCE-LCE registers could not be read.
    Unknown,
    /// The PCE-LCE words the registers held.
    Loaded(CeMapping),
    /// A live CE topology refresh failed to read back a confirmed mapping; blocks copy-class
    /// admission and topology-dependent CE queries (`GET_CE_PCE_MASK`, `GET_ALL_CAPS`) until
    /// a subsequent refresh publishes a verified `Loaded` mapping.
    Invalidated,
}

/// Bytes and words of the GPU object that no routine of this driver produces. The values a
/// GV100 has after the original's constructors are the defaults (all zero); the oracle
/// varies each to pin the handler logic.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GpuProps {
    /// GPU+0xe00 (IS_VIRTUAL).
    pub is_virtual: bool,
    /// Memory manager (GPU+0x1ed0) +0xd04, bUseVirtualCopyOnSuspend.
    pub use_virtual_copy_on_suspend: bool,
    /// GPU+0x4de6 (passthrough).
    pub passthru: bool,
    /// GPU+0x4de3, +0x4de4, +0x4de5, +0x90e, +0x4de2: simulation and emulation properties.
    /// On hardware `_nv030643rm` derives them from BAR0 0x1070 during the attach.
    pub simulation: [bool; 5],
    /// GPU+0xd38, the fourth field of 0x20801701. No attach routine writes it.
    pub subrevision: u8,
    /// GPU+0x52fc, reported by _nv057667rm for FB_INFO index 0x24.
    pub cache_only_mode: bool,
    /// GPU+0x541f, the reply of 0x20808162 on GV100.
    pub byte_541f: u8,
    /// GPU+0x6d66.., the replies of 0x20808159.
    pub byte_table: [u8; BYTE_TABLE_ENTRIES],
    /// GPU+0x1e2c: compute mode rules (0 default, 1 exclusive thread, 2 prohibited,
    /// 3 exclusive process). Set by 0x20800130, which has no body here.
    pub compute_mode_rules: u32,
    /// GPU+0x1e34: client that holds the compute-mode reservation, or 0.
    pub compute_reservation: u32,
    /// GPU+0x93f, an input of the host capabilities (0x801402).
    pub byte_93f: bool,
    /// OBJBIF+0xbf0..: the PCIe atomics records (0x2080182a). Zero after the constructors.
    pub atomics: Atomics,
    /// KernelRc watchdog request counts and flags (0x2080220c, 0x20802210).
    pub watchdog: Watchdog,
    /// GPU+0x91b: SW state persistence enabled flag (`0x800287` `_nv022214rm`, `0x800288` `_nv022215rm`).
    pub sw_state_persistence: bool,
    /// GPU+0x1e38: compute-prohibited / drain-and-reset toggle (`0x20800143` `_nv057903rm`, `0x20800144` `_nv057811rm`).
    pub byte_1e38: bool,
    /// Per-device CUDA limit refcount (`0x801909` `_nv022243rm` `device+0x198`).
    pub cuda_limit_refs: u32,
    /// `perf+0x881c8`: active clocking / power-mizer boost refcount (`0x2080a005`/`0x2080a006`).
    pub perf_boost_count: u32,
    /// `_nv029075rm+0x16c[0..3]`: resource lock counts (`0x20808163`/`0x20808164`).
    pub resource_locks: [u32; 3],
    /// Remove artificial 8-session concurrent NVENC limit (`0x20808163`, kind 0) on Pre-GSP GPUs
    /// when `unlock_nvenc_sessions=1` (matching GSP-RM `gsp_route::try_unlock_nvenc_acquire`).
    pub unlock_nvenc_sessions: bool,
    /// `rc+0x128`/`+0x129`: clean error history flags (`0x20802211`/`0x20802212`).
    pub rc_clean_err_hist: [u8; 2],
    /// `perf+0x337`: stateful perf flag (`0x2080a030` `_nv058385rm` / `0x2080a031` `_nv058522rm`).
    pub perf_flag_337: bool,
    /// Latest Xid 31 MMU fault status (`_nv041130rm` -> `0x83de030c` `mmuFaultInfo`).
    pub last_mmu_fault_valid: bool,
    pub last_mmu_fault_info: u32,
    /// Per-GPU HWPM & SM debugger (`0x83de`/`0x83df`/`0xb0cc`) state.
    pub hwpm: crate::gpu::hwpm::HwpmState,
    /// Compact live InfoROM cache populated from SPI/PROM (`inforom_spi`).
    pub inforom_valid: bool,
    pub inforom_obd_valid: bool,
    pub inforom_build_date: u32,
    pub inforom_img_version: [u8; 16],
    pub inforom_marketing: [u8; 24],
    pub inforom_serial: [u8; 16],
    pub inforom_part: [u8; 20],
    /// Per-GPU L2 persisting way reservation (`l2_cache`), CILP/GFXP preemption (`cilp_preempt`),
    /// Fan 2.0/3.0 PWM cooler (`fan_cooler`), and PCIe BIF/ASPM (`pcie_bif`).
    pub l2_cache: crate::gpu::l2_cache::L2CachePartition,
    pub preempt: crate::gpu::cilp_preempt::PreemptController,
    pub fan: crate::gpu::fan_cooler::FanCoolerState,
    pub pcie_bif: crate::gpu::pcie_bif::PcieBifState,
    /// Per-GPU RC watchdog (`rc_watchdog`) and eDP panel power sequencer (`edp_power`).
    pub rc_watchdog: crate::gpu::rc_watchdog::RcWatchdog,
    pub edp_power: crate::gpu::edp_power::EdpPowerSequencer,
}

impl GpuProps {
    pub const fn new() -> Self {
        Self {
            is_virtual: false,
            use_virtual_copy_on_suspend: false,
            passthru: false,
            simulation: [false; 5],
            subrevision: 0,
            cache_only_mode: false,
            byte_541f: 0,
            byte_table: [0; BYTE_TABLE_ENTRIES],
            compute_mode_rules: 0,
            compute_reservation: 0,
            byte_93f: false,
            atomics: Atomics::new(),
            watchdog: Watchdog::new(),
            sw_state_persistence: false,
            byte_1e38: false,
            cuda_limit_refs: 0,
            perf_boost_count: 0,
            resource_locks: [0; 3],
            unlock_nvenc_sessions: true,
            rc_clean_err_hist: [0; 2],
            perf_flag_337: false,
            last_mmu_fault_valid: false,
            last_mmu_fault_info: 0,
            hwpm: crate::gpu::hwpm::HwpmState::new(),
            inforom_valid: false,
            inforom_obd_valid: false,
            inforom_build_date: 0,
            inforom_img_version: [0; 16],
            inforom_marketing: [0; 24],
            inforom_serial: [0; 16],
            inforom_part: [0; 20],
            l2_cache: crate::gpu::l2_cache::L2CachePartition::gv100(),
            preempt: crate::gpu::cilp_preempt::PreemptController::gv100(),
            fan: crate::gpu::fan_cooler::FanCoolerState::new(),
            pcie_bif: crate::gpu::pcie_bif::PcieBifState::new(
                crate::gpu::pcie_bif::PcieSpeed::Gen3,
            ),
            rc_watchdog: crate::gpu::rc_watchdog::RcWatchdog::new(),
            edp_power: crate::gpu::edp_power::EdpPowerSequencer::new(),
        }
    }

    /// Applies a live SPI/PROM InfoROM snapshot into this GPU's compact RM cache,
    /// clearing any previous scan first so stale InfoROM / OBD fields never survive a rescan.
    pub fn apply_inforom(&mut self, ir: &crate::gpu::inforom_spi::LiveInfoRom) {
        self.inforom_valid = false;
        self.inforom_obd_valid = false;
        self.inforom_build_date = 0;
        clear(&mut self.inforom_img_version);
        clear(&mut self.inforom_marketing);
        clear(&mut self.inforom_serial);
        clear(&mut self.inforom_part);
        if !ir.valid {
            return;
        }
        self.inforom_valid = true;
        let _ = ir.format_image_version(&mut self.inforom_img_version);
        if let Some(obd) = ir.obd {
            self.inforom_obd_valid = true;
            self.inforom_build_date = obd.build_date;
            self.inforom_marketing = obd.marketing_name;
            self.inforom_serial = obd.serial_number;
            self.inforom_part = obd.part_number;
        }
    }

    /// Scans live BAR0 `NV_PROM_DATA` (`0x300000..0x3fffff`) into caller-supplied
    /// scratch storage (keeping kernel stack frames bounded) and applies any valid
    /// InfoROM / `OBD` metadata to this GPU's RM property cache before controls dispatch.
    #[inline(never)]
    pub fn populate_inforom_from_prom<R: crate::gpu::registers::RegisterIo>(
        &mut self,
        regs: &mut R,
        scratch: &mut crate::gpu::inforom_spi::InfoRomScanScratch,
    ) {
        crate::gpu::inforom_spi::scan_inforom_from_prom_with_scratch(regs, scratch);
        self.apply_inforom(&scratch.info);
    }
}

impl Default for GpuProps {
    fn default() -> Self {
        Self::new()
    }
}

impl GpuFacts {
    /// Architecture-appropriate baseline `(base_gpc_khz, boost_gpc_khz, mclk_khz)` defaults
    /// for Pre-GSP families when no live PMU/PLL reading has overridden them (#141).
    /// A zero `mclk_khz` means the memory clock is unknown until a live reading arrives.
    pub fn arch_clock_defaults(boot0: u32) -> (u32, u32, u32) {
        let arch = (((boot0 >> 3) & 0x20) | ((boot0 >> 24) & 0x1f)) << 4;
        let imp = (boot0 >> 20) & 0xf;
        match (arch, imp) {
            (0x150, 0xb) => Self::gv11b_clock_defaults(),
            // GP100 (Tesla P100 / CMP 100-100): 1189.5 MHz base, 1328 MHz boost, 715.5 MHz HBM2.
            (0x130, 0x0) => (1_189_500, 1_328_000, 715_500),
            // GP102..GP108 (Pascal GDDR5/GDDR5X): 1480.5 MHz base, 1582 MHz boost, 1251 MHz MCLK.
            (0x130, _) => (1_480_500, 1_582_000, 1_251_000),
            // GM10x / GM20x (Maxwell): 1126.5 MHz base, 1215 MHz boost, 1752 MHz MCLK.
            (0x110 | 0x120, _) => (1_126_500, 1_215_000, 1_752_000),
            // GV100 (Tesla V100) and default: 1290 MHz base, 1530 MHz boost, 877.5 MHz HBM2.
            _ => (1_290_000, 1_530_000, 877_500),
        }
    }

    /// GV11B (Xavier) has no VBIOS P-state table: BPMP owns GPCCLK and EMC.
    /// Base and boost are the BPMP OPP ceilings of the default and maximum
    /// nvpmodel power envelopes. EMC is SoC DRAM, not a GPU MCLK, so it is
    /// left unknown (0) rather than borrowed from another board.
    fn gv11b_clock_defaults() -> (u32, u32, u32) {
        use crate::gpu::gv11b_dvfs::max_gpcclk_for_power_mw;
        use crate::rmapi::nvml_ctrl::GV11B_PWR_LIMITS;

        let base_khz = max_gpcclk_for_power_mw(GV11B_PWR_LIMITS.default_mw);
        let boost_khz = max_gpcclk_for_power_mw(GV11B_PWR_LIMITS.max_mw);
        (base_khz, boost_khz, 0)
    }

    pub fn new(boot0: u32, device_id: u32, subsystem_id: u32, revision: u8) -> Self {
        let arch = (((boot0 >> 3) & 0x20) | ((boot0 >> 24) & 0x1f)) << 4;
        let imp = (boot0 >> 20) & 0xf;
        let (base_gpc_khz, _, default_mclk_khz) = Self::arch_clock_defaults(boot0);
        let default_pwr_mw =
            crate::rmapi::nvml_ctrl::pwr_limits_for_board([arch, imp, 0], device_id).default_mw;
        Self {
            primary_device: false,
            mobile: false,
            boot0,
            pci_device_id: device_id,
            pci_subsystem_id: subsystem_id,
            pci_revision: revision as u32,
            pci_class: 0,
            display_fuse: None,
            swept: false,
            ce: CeState::NotLoaded,
            gp104_topology: None,
            video: None,
            vram_total_bytes: 0,
            bars: None,
            fb_topology: None,
            gr_fs: None,
            gv100_gr_static_info_loaded: false,
            fb_geo: None,
            ecc_enabled: false,
            active_nvlink_mask: 0,
            nvlink_links: [crate::gpu::nvlink::NvlinkLiveLinkInfo {
                active: false,
                remote_gpu_id: 0,
                remote_link: 0,
            }; 6],
            // 0 = unknown until a valid live hardware thermal reading arrives (#141 fail-safe:
            // never report a synthetic healthy temperature to chassis fan daemons).
            temp_celsius: 0,
            gpu_initialized: false,
            uuid: [0; 16],
            gpu_name: [0; 64],
            gp100_inforom: None,
            bios_version: 0x8800_4300,
            bios_oem_version: 0x03,
            vbios_clocks: None,
            perf_test_spec: None,
            vbios_ecc_capable: None,
            gp100_pdi: None,
            vbios_chip_sku: [0; 4],
            live_gpc_khz: base_gpc_khz,
            live_xbar_khz: 0x0012_c4b0, // 1230 MHz
            live_sys_khz: 0x0012_4f80,  // 1200 MHz
            live_nvd_khz: 0x0011_bb10,  // 1162 MHz
            live_mclk_khz: default_mclk_khz,
            live_mclk_observed: false,
            live_pstate_low_power: false,
            live_power_mw: 0, // 0 = no live PMGR/INA3221 telemetry yet
            power_limit_mw: default_pwr_mw,
            locked_gpc_range: crate::gpu::gv100_p0_boost::LockedGpcRange::UNLOCKED,
            vbios_pwr_limits: None,
            vbios_ina3221: None,
            live_gpu_util_pct: 0,
            live_mem_util_pct: 0,
            live_volt_uv: 830_000, // 0.83 V VBIOS boot voltage
            vbios_volt_pwm: None,
            live_fan_pwm_fxp16: None,
            live_ecc_dram_sbe: 0,
            live_ecc_dram_dbe: 0,
            live_ecc_per_fbpa_sbe: [core::hint::black_box(0); 16],
            live_ecc_per_fbpa_dbe: [core::hint::black_box(0); 16],
            live_ecc_baseline_set: false,
            live_ecc_base_sbe: [core::hint::black_box(0); 16],
            live_ecc_base_dbe: [core::hint::black_box(0); 16],
            pcie_link_caps: None,
            props: GpuProps::new(),
        }
    }
    /// Updates session-volatile BAR0 FBPA DRAM ECC counts from a raw hardware register
    /// snapshot. The first snapshot after driver load establishes the baseline so sticky
    /// FBPA hardware latches from prior loads start at zero; if a hardware counter drops
    /// below its baseline (external reset), that partition's baseline resets to zero.
    pub fn update_live_ecc_snapshot(&mut self, raw_sbe: &[u16; 16], raw_dbe: &[u16; 16]) {
        if !self.live_ecc_baseline_set {
            let mut i = 0usize;
            while i < 16 {
                // `black_box` prevents LLVM loop-idiom from turning these 16-element
                // copies/zeroes into `memcpy`/`memset` GOT relocations in `nvidia_rs.ko`.
                self.live_ecc_base_sbe[i] = core::hint::black_box(raw_sbe[i]);
                self.live_ecc_base_dbe[i] = core::hint::black_box(raw_dbe[i]);
                self.live_ecc_per_fbpa_sbe[i] = core::hint::black_box(0);
                self.live_ecc_per_fbpa_dbe[i] = core::hint::black_box(0);
                i += 1;
            }
            self.live_ecc_dram_sbe = 0;
            self.live_ecc_dram_dbe = 0;
            self.live_ecc_baseline_set = true;
            return;
        }
        let mut total_sbe = 0u64;
        let mut total_dbe = 0u64;
        let mut i = 0usize;
        while i < 16 {
            let s = core::hint::black_box(raw_sbe[i]);
            let d = core::hint::black_box(raw_dbe[i]);
            if s < self.live_ecc_base_sbe[i] {
                self.live_ecc_base_sbe[i] = 0;
            }
            if d < self.live_ecc_base_dbe[i] {
                self.live_ecc_base_dbe[i] = 0;
            }
            let ds = s - self.live_ecc_base_sbe[i];
            let dd = d - self.live_ecc_base_dbe[i];
            self.live_ecc_per_fbpa_sbe[i] = core::hint::black_box(ds);
            self.live_ecc_per_fbpa_dbe[i] = core::hint::black_box(dd);
            total_sbe = total_sbe.saturating_add(u64::from(ds));
            total_dbe = total_dbe.saturating_add(u64::from(dd));
            i += 1;
        }
        self.live_ecc_dram_sbe = total_sbe;
        self.live_ecc_dram_dbe = total_dbe;
    }
    /// State of the class database, when its inputs are known. After the sweep the display
    /// fuse decides which records are left; without a read of it the list is unavailable.
    pub fn class_stage(&self) -> Option<Stage> {
        if !self.swept {
            return Some(Stage::Constructed);
        }
        let fuse = self
            .display_fuse
            .or_else(|| self.is_gv11b().then_some(DisplayFuse { jtag: 0, fuse: 1 }))?;
        if let Some(topology) = self.gp104_topology {
            return Some(Stage::Loaded(fuse, !u32::from(topology.present)));
        }
        Some(match self.ce {
            CeState::Loaded(mapping) => kernel_ce::stage(fuse, &mapping),
            // With the mapping unknown the class list is taken as unaffected, which holds
            // unless every copy engine is stubbed.
            CeState::NotLoaded | CeState::Unknown => Stage::Swept(fuse),
            // Failed post-switch snapshot: stub all 9 copy engines so copy-class admission is
            // blocked until a subsequent refresh reads back a verified CE mapping.
            CeState::Invalidated => Stage::Loaded(fuse, 0x1ff),
        })
    }
    /// The class database the engine table is built from; unknown on GV100 when the copy-engine
    /// registers were not read. Maxwell/Pascal fall back to `Stage::Swept(fuse)`.
    pub fn engine_stage(&self) -> Option<Stage> {
        if self.swept
            && matches!(self.ce, CeState::Unknown | CeState::Invalidated)
            && self.is_gv100()
        {
            return None;
        }
        self.class_stage()
    }
    /// `_nv030823rm`: architecture, implementation and revision from PMC_BOOT_0.
    pub fn arch(&self) -> [u32; 3] {
        let boot0 = self.boot0;
        let architecture = (boot0 >> 3 & 0x20 | boot0 >> 24 & 0x1f) << 4;
        let implementation = boot0 >> 20 & 0xf;
        let revision = (boot0 >> 4 & 0xf) << 4 | boot0 & 0xf;
        [architecture, implementation, revision]
    }
    /// GMMU format of the chip's architecture; an architecture `chip_arch` does not list
    /// answers as version 2, which is what this module assumed for every chip before.
    pub fn mmu_format(&self) -> MmuFormat {
        ArchFamily::from_boot42_arch(self.arch()[0] >> 4)
            .map_or(MmuFormat::Ver2, ArchFamily::mmu_format)
    }
    /// Big page size of a space that names none on this chip (`vaspace::default_big_page`).
    /// GM10x (arch 0x11: GM107, GM108) is the family whose instance block has no
    /// per-space big page bit (`ChipProfile::supports_per_vas_big_page`).
    pub fn default_big_page(&self) -> u32 {
        let family = ArchFamily::from_boot42_arch(self.arch()[0] >> 4);
        vaspace::default_big_page(
            self.mmu_format(),
            !matches!(family, Some(ArchFamily::Maxwell1)),
        )
    }
    /// The space a device of VA mode 0 or 1 is constructed with on this chip.
    pub fn default_space(&self) -> VaSpace {
        VaSpace::device_default(self.mmu_format(), self.default_big_page())
    }
    /// The stock chip index (`_nv005860rm` and the other property initializers) of a Maxwell or
    /// Pascal GPU, from its PMC_BOOT_0 architecture and implementation through the chip profiles.
    /// `None` for every other GPU, Tegra parts and GV100 included.
    pub fn maxwell_pascal_chip_index(&self) -> Option<u32> {
        self.maxwell_pascal_chip().map(|profile| profile.hal_index)
    }
    /// The chip profile of a Maxwell or Pascal GPU (see `maxwell_pascal_chip_index`).
    pub fn maxwell_pascal_chip(
        &self,
    ) -> Option<&'static crate::gpu::legacy_hal::chip::ChipProfile> {
        let [architecture, implementation, _] = self.arch();
        let architecture = u8::try_from(architecture >> 4).ok()?;
        crate::gpu::legacy_hal::chip::profile_for_arch_impl(architecture, implementation as u8)
    }
    /// The chip the commands of this module were established for (`GV100`, `0x140:0`).
    pub fn is_gv100(&self) -> bool {
        let [architecture, implementation, _] = self.arch();
        (architecture, implementation) == (0x140, 0)
    }
    /// MCLK (kHz) reported for a virtual P-state (`0x2080a026`): the VBIOS P0 rating until a
    /// live sample arrives, then the larger of that rating (or the architecture default) and
    /// the live clock. On Maxwell (`GM10x` / `GM20x`) the rating comes from P-state Table 4.0
    /// clock domain 3 (`_nv058431rm` -> `_nv050458rm` -> `_nv050425rm`; #1251, #1314).
    ///
    /// Kept out of line so the control handler's stack frame stays within the kernel object's
    /// 1,024-byte limit (`tools/check_kernel_module.py`).
    #[inline(never)]
    pub fn vp_mclk_khz(&self) -> u32 {
        let rating = self.vbios_clocks.map_or(0, |c| c.p0_mclk_khz);
        if !self.live_mclk_observed && rating != 0 {
            return rating;
        }
        let (_, _, default) = Self::arch_clock_defaults(self.boot0);
        let p0 = if rating != 0 { rating } else { default };
        p0.max(self.live_mclk_khz)
    }
    /// Tesla P100 (`GP100`, `0x130:0`).
    pub fn is_gp100(&self) -> bool {
        let [architecture, implementation, _] = self.arch();
        (architecture, implementation) == (0x130, 0)
    }
    /// The InfoROM read from the flash file system, on a Tesla P100 PCIe 16 GB (GP100,
    /// 10de:15f8) only; `None` on every other chip and board, or when it was not found.
    pub fn gp100_pcie_16gb_inforom(
        &self,
    ) -> Option<&'static crate::gpu::gp100_inforom::Gp100InfoRom> {
        self.gp100_inforom
            .filter(|_| self.is_gp100() && self.pci_device_id >> 16 == 0x15f8)
    }
    /// The board's power policy envelope: VBIOS `PWR_POLICY` limits when captured,
    /// falling back to `nvml_ctrl::pwr_limits_for_board`.
    pub fn pwr_limits(&self) -> crate::rmapi::nvml_ctrl::PwrLimits {
        self.vbios_pwr_limits.unwrap_or_else(|| {
            crate::rmapi::nvml_ctrl::pwr_limits_for_board(self.arch(), self.pci_device_id)
        })
    }
    /// Applies VBIOS `PWR_POLICY` limits discovered during bring-up. When no explicit user
    /// override is active (`!has_user_override`) and `power_limit_mw` is still at the
    /// previous default, updates it to `limits.default_mw`; otherwise preserves an explicit
    /// operator setting within `[limits.min_mw, limits.max_mw]` (clamping only if out of
    /// range). Ignores malformed bounds.
    pub fn set_vbios_pwr_limits(
        &mut self,
        limits: crate::rmapi::nvml_ctrl::PwrLimits,
        has_user_override: bool,
    ) {
        if !limits.is_ordered() {
            return;
        }
        let prev_default = self.pwr_limits().default_mw;
        self.vbios_pwr_limits = Some(limits);
        self.power_limit_mw = limits.retarget(
            self.power_limit_mw,
            !has_user_override && self.power_limit_mw == prev_default,
        );
    }
    /// Clears any cached VBIOS `PWR_POLICY` limits so the board falls back to
    /// `nvml_ctrl::pwr_limits_for_board`. Preserves an explicit operator override within
    /// the fallback envelope.
    pub fn clear_vbios_pwr_limits(&mut self, has_user_override: bool) {
        let Some(prev) = self.vbios_pwr_limits.take() else {
            return;
        };
        self.power_limit_mw = self.pwr_limits().retarget(
            self.power_limit_mw,
            !has_user_override && self.power_limit_mw == prev.default_mw,
        );
    }
    /// Any pre-GSP GPU (Maxwell GM10x/GM20x, Pascal GP100..GP108, Volta GV100, Xavier GV11B).
    pub fn is_pre_gsp(&self) -> bool {
        matches!(self.arch()[0], 0x110 | 0x120 | 0x130 | 0x140) || self.is_gv11b()
    }
    /// An Ampere GA10x GPU (GA102..GA107), driven through GSP-RM.
    pub fn is_ga10x(&self) -> bool {
        let [architecture, implementation, _] = self.arch();
        architecture == 0x170 && implementation >= 2
    }
    /// Any Turing through Rubin GPU (`arch >= 0x160`) driven through GSP-RM.
    pub fn uses_gsp_rm(&self) -> bool {
        let [architecture, _, _] = self.arch();
        architecture >= 0x160
    }
    /// Whether this GPU admits display RM objects (`0x0073`, `0xc370`, `0xc372`,
    /// NvDisplay channels) and display ContextDMA binding: true for GSP-RM GPUs and
    /// for pre-GSP GPUs whose `DisplayFuse` confirmed display hardware is present.
    pub fn allows_display_rm_objects(&self) -> bool {
        self.uses_gsp_rm() || self.display_fuse.is_some_and(|fuse| fuse.display_present())
    }
    /// Architecture `DisplayProfile` for this GPU, when `boot0` resolves to a known family.
    pub fn display_profile(&self) -> Option<crate::gpu::display::DisplayProfile> {
        let [architecture, implementation, _] = self.arch();
        let boot42_arch = architecture >> 4;
        let family = crate::gpu::chip_arch::ArchFamily::from_boot42_arch(boot42_arch)?;
        Some(crate::gpu::display::DisplayProfile::for_chip(
            family,
            boot42_arch,
            implementation,
        ))
    }
    /// Whether this GPU admits a specific display RM class `rm_class`: GSP-RM GPUs preserve
    /// existing GSP routing, while pre-GSP GPUs require both a confirmed unfused `DisplayFuse`
    /// and that `rm_class` is supported by this GPU's architecture `DisplayProfile`.
    pub fn allows_display_rm_class(&self, rm_class: u32) -> bool {
        if self.uses_gsp_rm() {
            return true;
        }
        if !self.display_fuse.is_some_and(|fuse| fuse.display_present()) {
            return false;
        }
        self.display_profile()
            .is_some_and(|p| p.supports_rm_class(rm_class))
    }
    /// Any Turing–Blackwell GPU driven through GSP-RM (`TU10x`/`TU11x`, `GA100`/`GA10x`,
    /// `AD10x`, `GH100`, `GB10x`/`GB20x`).
    pub fn is_gsp_rm(&self) -> bool {
        matches!(
            self.arch()[0],
            0x160 | 0x170 | 0x180 | 0x190 | 0x1a0 | 0x1b0
        )
    }
    /// `NV2080_CTRL_CMD_FB_GET_SEMAPHORE_SURFACE_LAYOUT` (`0x2080_1352`,
    /// `subdeviceCtrlCmdGbGetSemaphoreSurfaceLayout_IMPL` `0x257160`) caps:
    /// bit 0 = `isMonitoredFenceSupported`, bit 1 = `is64BitSemaphores`.
    /// Volta (`0x140`) / Turing (`0x160`) -> `0`; Ampere (`0x170`) and newer -> `0x3`.
    pub fn semsurf_caps(&self) -> u32 {
        let [architecture, _, _] = self.arch();
        if architecture >= 0x170 {
            0x3
        } else {
            0x0
        }
    }
    /// Tegra194 Xavier integrated Volta GPU (`GV11B`, `0x150:0xb` / `0x15b`).
    pub fn is_gv11b(&self) -> bool {
        let [architecture, implementation, _] = self.arch();
        (architecture, implementation) == (0x150, 0xb)
    }
    /// Discrete (`GV100`) or integrated Xavier (`GV11B`) Volta GPU.
    pub fn is_volta(&self) -> bool {
        self.is_gv100() || self.is_gv11b()
    }
    /// Current performance state index (`0` for `P0`, `8` for `P8`) derived from the
    /// idle P-state governor flag and live GPC clock (kHz).
    pub fn pstate_index_for(low_power: bool, live_gpc_khz: u32) -> u32 {
        if low_power || (live_gpc_khz > 0 && live_gpc_khz < 555_000) {
            8
        } else {
            0
        }
    }
    /// Current performance state index (`0` for `P0`, `8` for `P8`) for this GPU.
    pub fn current_pstate_index(&self) -> u32 {
        Self::pstate_index_for(self.live_pstate_low_power, self.live_gpc_khz)
    }
}

/// System-wide inputs of the commands above.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SystemProps {
    /// System object +0x67 (0x27b).
    pub memop: bool,
    /// System object +0x6c, +0x6d, +0x6e (0x136).
    pub fabric: [bool; 3],
    /// System object +0xa4, +0xa5, +0xa7, +0xa8: confidential-computing state of the CPU
    /// side, which the original takes from the `os_cc_*` probes at construction.
    pub cc: [bool; 4],
    /// `os_is_grid_supported()`.
    pub grid_supported: bool,
    /// The chipset object (system+0x208): inputs of the host capabilities (0x801402).
    pub chipset: Chipset,
    /// Whether `cpu_info` has been populated from the host OS.
    pub cpu_info_valid: bool,
    /// Host CPU facts reported by `NV0000_CTRL_CMD_SYSTEM_GET_CPU_INFO` (0x102).
    pub cpu_info: crate::rmapi::client::HostCpuInfo,
}

impl SystemProps {
    pub const fn new() -> Self {
        Self {
            memop: false,
            fabric: [false; 3],
            cc: [false; 4],
            grid_supported: false,
            chipset: Chipset::new(),
            cpu_info_valid: false,
            cpu_info: crate::rmapi::client::HostCpuInfo::new(),
        }
    }
}

impl Default for SystemProps {
    fn default() -> Self {
        Self::new()
    }
}

fn put(params: &mut [u8], offset: usize, value: u32) {
    params[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
}
fn get(params: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes(params[offset..offset + 4].try_into().unwrap())
}
fn quad(params: &[u8], offset: usize) -> u64 {
    u64::from_le_bytes(params[offset..offset + 8].try_into().unwrap())
}
/// A byte copy the compiler does not lower to a `memcpy` call: the kernel build of this
/// crate cannot link one.
fn copy_block(target: &mut [u8], source: &[u8]) {
    for (to, from) in target.iter_mut().zip(source) {
        *to = core::hint::black_box(*from);
    }
}
fn clear(params: &mut [u8]) {
    for byte in params.iter_mut() {
        *byte = core::hint::black_box(0);
    }
}
/// A physical (not virtual, GPU+0xe00 clear) pre-GSP GPU for which the original builds no
/// KernelNvlink child. Virtual GPUs, GSP-RM GPUs and chips the original's chip HAL does not
/// map keep the GV100-shaped replies this module answered before.
fn physical_pre_gsp_without_kernel_nvlink(gpu: &GpuFacts) -> bool {
    let [architecture, implementation, _] = gpu.arch();
    gpu.is_pre_gsp()
        && !gpu.props.is_virtual
        && crate::gpu::nvlink::pre_gsp_kernel_nvlink_present(architecture, implementation)
            == Some(false)
}

/// The Tesla P100 PCIe 16 GB board (GP100, 10de:15f8), where stock 580.178.04 enables no
/// NVLink link [O] (the SXM2 module, 10de:15f9, has four links); the 12 GB PCIe board
/// (10de:15f7) was not observed and keeps its prior answers.
fn is_gp100_pcie_16gb(gpu: &GpuFacts) -> bool {
    gpu.is_gp100() && gpu.pci_device_id >> 16 == 0x15f8
}

/// `0x2080a097` on GP100: the two words stock 580.178.04 puts after a domain's percentage on a
/// Tesla P100 (recorded under a compute load, the same on two boards). No public header names them.
const fn gp100_utilization_v2_extra(domain: u32) -> Option<(u32, u32)> {
    match domain {
        0x1000 => Some((40, 20)),
        0x10 => Some((58, 29)),
        _ => None,
    }
}

/// GP100's doubled ("2x") clock domains (`NV2080_CTRL_CLK_DOMAIN_*` legacy bits, as in
/// nvgpu's public `include/nvgpu/pmu/clk/clk.h`). Stock 580.178.04 maps a Tesla P100's public
/// graphics clock to GPC2CLK at 50 % and video to SYS2CLK at 50 %, and NVML scales by that
/// map: nvidia-smi shows half of every GPC2CLK / SYS2CLK value it reads [O].
const GP100_GPC2CLK: u32 = 0x1000;
const GP100_SYS2CLK: u32 = 0x8000;

/// `0x20809064` on GP100: (clock domain, flags, percent) for a public domain, as stock
/// answers on a Tesla P100 [O]. Memory is MCLK, 1, 100 as on every chip.
const fn gp100_public_clock_domain(public: u32) -> Option<(u32, u32, u32)> {
    match public {
        0x1 => Some((GP100_GPC2CLK, 1, 50)),
        0x4 => Some((0x10, 1, 100)),
        0x8 => Some((GP100_SYS2CLK, 0, 50)),
        _ => None,
    }
}

/// `0x20809001` on GP100. ALL is stock's answer on a Tesla P100 [O]: MCLK, HOSTCLK, GPC2CLK,
/// LTC2CLK, XBAR2CLK, SYS2CLK, HUB2CLK, UTILSCLK, PWRCLK, PCIEGENCLK. PROGRAMMABLE_ONLY is the
/// word stock's `0x20809019` answer carries after ALL (offset 0x14, ALL at 0x10) [O]; the
/// control itself was not recorded with type 1.
const fn gp100_clock_domains(dom_type: u32) -> u32 {
    match dom_type {
        0 => 0x002d_f030,
        1 => 0x0029_f000,
        _ => 0,
    }
}

/// `0x20809004` on GP100: GPC2CLK and SYS2CLK, the 2x domains nvidia-smi reads for the
/// graphics and video clocks [O], are twice the live 1x clock (kHz), so that the shown value
/// is the live clock. The other 2x domains are answered 0 like any domain nothing measures.
fn gp100_doubled_clock_khz(gpu: &GpuFacts, domain: u32) -> Option<u32> {
    let live_khz = match domain {
        GP100_GPC2CLK => gpu.live_gpc_khz,
        GP100_SYS2CLK => gpu.live_sys_khz,
        _ => return None,
    };
    Some(live_khz.saturating_mul(2))
}

/// 0x800289 `NV0080_CTRL_CMD_GPU_GET_VIRTUALIZATION_MODE` (8 bytes): mode word and the GRID
/// byte; the three bytes after it are not written. Modes 3 and 4 need a vGPU hypervisor
/// host, which Linux bare metal is not (`os_is_vgx_hyper` is false).
pub fn virtualization_mode(system: &SystemProps, gpu: &GpuProps, params: &mut [u8]) -> NvStatus {
    params[4] = u8::from(system.grid_supported);
    let mode = if gpu.is_virtual {
        2
    } else if gpu.passthru {
        1
    } else {
        0
    };
    put(params, 0, mode);
    status::OK
}

/// 0x20800119 `NV2080_CTRL_CMD_GPU_GET_SIMULATION_INFO` (4 bytes) for a chip that is not
/// one of the two the closed handler special-cases (`_nv054300rm`; GV100 is neither).
pub fn simulation_info(gpu: &GpuProps, params: &mut [u8]) -> NvStatus {
    let [p4de3, p4de4, p4de5, p90e, p4de2] = gpu.simulation;
    let kind = if p4de3 {
        1
    } else if p4de4 {
        3
    } else if p4de5 {
        4
    } else if p90e {
        5
    } else if p4de2 {
        0xffff_ffff
    } else {
        0
    };
    put(params, 0, kind);
    status::OK
}

/// 0x20801701 `NV2080_CTRL_CMD_MC_GET_ARCH_INFO` (16 bytes).
pub fn arch_info(gpu: &GpuFacts, params: &mut [u8]) -> NvStatus {
    let [architecture, implementation, revision] = gpu.arch();
    clear(params);
    put(params, 0, architecture);
    put(params, 4, implementation);
    put(params, 8, revision);
    params[12] = gpu.props.subrevision;
    status::OK
}

/// 0x20801801 `NV2080_CTRL_CMD_BUS_GET_PCI_INFO` (16 bytes) of a PCI GPU.
pub fn pci_info(gpu: &GpuFacts, params: &mut [u8]) -> NvStatus {
    put(params, 0, gpu.pci_device_id);
    put(params, 4, gpu.pci_subsystem_id);
    put(params, 8, gpu.pci_revision);
    put(params, 12, gpu.pci_device_id >> 16);
    status::OK
}

/// 0x2080183c `NV2080_CTRL_CMD_BUS_GET_PCI_INFO_V2` (28 bytes): the four words of
/// `pci_info`, then `pciProgrammingInterface`, `pciSubClass` and `pciBaseClass` (u32 each).
pub fn pci_info_v2(gpu: &GpuFacts, params: &mut [u8]) -> NvStatus {
    if params.len() != 28 {
        return status::INVALID_PARAM_STRUCT;
    }
    pci_info(gpu, params);
    put(params, 16, gpu.pci_class & 0xff);
    put(params, 20, (gpu.pci_class >> 8) & 0xff);
    put(params, 24, (gpu.pci_class >> 16) & 0xff);
    status::OK
}

/// 0x20801803 `NV2080_CTRL_CMD_BUS_GET_PCI_BAR_INFO` (`_nv057434rm` [A], 200 bytes):
/// `params[0..4] = pciBarCount` (4 on GV100: BAR0, BAR1, BAR2, plus zero BAR3), entries at
/// `8 + 24*i` = `{ flags: 0, barSize_MiB: size >> 20, barSizeBytes: u64, barOffset: u64 }`,
/// remaining entries up to 8 zeroed.
pub fn pci_bar_info(bars: &PciBars, params: &mut [u8]) -> NvStatus {
    clear(params);
    put(params, 0, 4);
    let entries = [
        (bars.bar0, bars.bar0_size),
        (bars.bar1, bars.bar1_size),
        (bars.bar2, bars.bar2_size),
        (0, 0),
    ];
    for (index, &(offset, size)) in entries.iter().enumerate() {
        let base = 8 + 24 * index;
        put(params, base, 0);
        put(params, base + 4, (size >> 20) as u32);
        put(params, base + 8, size as u32);
        put(params, base + 12, (size >> 32) as u32);
        put(params, base + 16, offset as u32);
        put(params, base + 20, (offset >> 32) as u32);
    }
    status::OK
}

/// 0x20800110 `NV2080_CTRL_CMD_GPU_GET_NAME_STRING` (`_nv057825rm` [A], 132 bytes in 580,
/// 68 bytes in R620 `620.73.04`).
pub fn gpu_name_string(gpu: &GpuFacts, params: &mut [u8]) -> NvStatus {
    if params.len() < 8 {
        return status::INVALID_PARAM_STRUCT;
    }
    let flags = get(params, 0);
    let gsp_name_len = gpu
        .gpu_name
        .iter()
        .position(|&b| b == 0)
        .unwrap_or(gpu.gpu_name.len());
    let vendor = (gpu.pci_device_id & 0xffff) as u16;
    let device = (gpu.pci_device_id >> 16) as u16;
    let subvendor = (gpu.pci_subsystem_id & 0xffff) as u16;
    let subdevice = (gpu.pci_subsystem_id >> 16) as u16;
    let product_name = if device != 0 && (vendor == 0x10de || vendor == 0) {
        crate::hardware::product(device, subvendor, subdevice).map(|p| p.name.as_bytes())
    } else {
        None
    };
    let name: &[u8] = if gsp_name_len > 0 {
        &gpu.gpu_name[..gsp_name_len]
    } else if let Some(name) = product_name {
        name
    } else {
        let arch = (gpu.boot0 >> 20) & 0x1ff;
        match arch {
            0x110..=0x11f => b"NVIDIA Maxwell GM10x",
            0x120..=0x12f => b"NVIDIA Maxwell GM20x",
            0x130 => b"Tesla P100",
            0x131..=0x13f => b"NVIDIA Pascal GP10x",
            0x140..=0x14f => b"Tesla V100",
            0x15b => b"NVIDIA Jetson AGX Xavier (GV11B)",
            0x150..=0x15f => b"NVIDIA Volta Integrated GPU",
            0x160..=0x16f => b"NVIDIA Turing GPU",
            0x170 => b"NVIDIA A100",
            0x171..=0x17f => b"NVIDIA Ampere GA10x",
            0x190..=0x19f => b"NVIDIA Ada Lovelace AD10x",
            0x180..=0x18f => b"NVIDIA H100",
            0x1a0..=0x1bf => b"NVIDIA Blackwell GPU",
            _ => b"Tesla V100",
        }
    };
    let str_bytes = params.len() - 4;
    for byte in &mut params[4..] {
        *byte = core::hint::black_box(0);
    }
    match flags {
        0 => {
            let max_chars = str_bytes.saturating_sub(1);
            for (index, &byte) in name.iter().take(max_chars).enumerate() {
                params[4 + index] = byte;
            }
            status::OK
        }
        1 => {
            let max_chars = (str_bytes / 2).saturating_sub(1);
            for (index, &byte) in name.iter().take(max_chars).enumerate() {
                params[4 + 2 * index] = byte;
                params[4 + 2 * index + 1] = 0;
            }
            status::OK
        }
        _ => status::INVALID_ARGUMENT,
    }
}

/// 0x20800111 `NV2080_CTRL_CMD_GPU_GET_SHORT_NAME_STRING` (`_nv057842rm` -> `_nv030699rm` [A], 64 bytes).
///
/// Tesla M60 (`10de:13f2`, GM204GL): "GM204GL-A", as stock 580.178.04 answers [O].
/// Tesla P100 PCIe 16 GB (`10de:15f8`): "GP100GL-A", as stock 580.178.04 answers [O]. Other
/// GP100 boards keep "GP100" (not observed).
/// GTX 850M (`10de:1391`, GM107): "GM107-A", as stock 580.196.11 answers [O]. Other GM107
/// boards keep "GM10x" (not observed).
pub fn gpu_short_name_string(gpu: &GpuFacts, params: &mut [u8]) -> NvStatus {
    clear(params);
    let arch = (gpu.boot0 >> 20) & 0x1ff;
    let short: &[u8] = match arch {
        0x117 if gpu.pci_device_id >> 16 == 0x1391 => b"GM107-A",
        0x110..=0x11f => b"GM10x",
        0x124 if gpu.pci_device_id >> 16 == 0x13f2 => b"GM204GL-A",
        0x120..=0x12f => b"GM20x",
        0x130 if gpu.pci_device_id >> 16 == 0x15f8 => b"GP100GL-A",
        0x130 => b"GP100",
        0x132 if gpu.pci_device_id >> 16 == 0x1b38 => b"GP102GL-A",
        0x132 if gpu.pci_device_id >> 16 == 0x1b06 => b"GP102-A",
        0x131..=0x13f => b"GP10x",
        0x140..=0x14f => b"GV100GL-A",
        0x15b => b"GV11B",
        0x150..=0x15f => b"GV11x",
        0x160..=0x16f => b"TU10x",
        0x170 => b"GA100",
        0x171..=0x17f => b"GA10x",
        0x180..=0x18f => b"GH100",
        0x190..=0x19f => b"AD10x",
        0x1a0..=0x1bf => b"GB10x",
        _ => b"NVIDIA",
    };
    for (index, &byte) in short.iter().enumerate() {
        if index < params.len() {
            params[index] = byte;
        }
    }
    status::OK
}

/// Architecture- and GSP-aware `0x20800111` `NV2080_CTRL_CMD_GPU_GET_SHORT_NAME_STRING` handler.
pub fn gpu_short_name_string_for_gpu(
    gpu: &GpuFacts,
    gsp_short_name: &[u8; 64],
    params: &mut [u8],
) -> NvStatus {
    if params.len() < 64 {
        return status::INVALID_ARGUMENT;
    }
    let gsp_len = gsp_short_name
        .iter()
        .position(|&b| b == 0)
        .unwrap_or(gsp_short_name.len());
    if gsp_len > 0 {
        clear(params);
        for (index, &byte) in gsp_short_name[..gsp_len]
            .iter()
            .take(params.len().min(63))
            .enumerate()
        {
            params[index] = byte;
        }
        return status::OK;
    }
    if gpu.is_ga10x() && gpu.arch()[1] == 6 {
        clear(params);
        for (index, &byte) in b"GA106".iter().enumerate() {
            params[index] = byte;
        }
        return status::OK;
    }
    gpu_short_name_string(gpu, params)
}

/// 0x20803801 `NV2080_CTRL_CMD_GRMGR_GET_GR_FS_INFO` (`_nv057954rm` [D], 1928 bytes).
pub fn grmgr_fs_info(fs: &GrFloorsweeping, params: &mut [u8]) -> NvStatus {
    let num_queries = u16::from_le_bytes([params[0], params[1]]) as usize;
    if num_queries > 0x60 {
        return status::INVALID_ARGUMENT;
    }
    if num_queries == 0 {
        return NvStatus(0x10006);
    }
    for index in 0..num_queries {
        let base = 8 + 20 * index;
        let query_type = u16::from_le_bytes([params[base], params[base + 1]]);
        let query_status = match query_type {
            1 => {
                put(params, base + 8, fs.gpc_mask);
                status::OK.0
            }
            2 => {
                let phys_id = get(params, base + 8);
                if phys_id < 32 && fs.gpc_mask & (1u32 << phys_id) != 0 {
                    let logical = (fs.gpc_mask & ((1u32 << phys_id) - 1)).count_ones();
                    put(params, base + 12, logical);
                    status::OK.0
                } else {
                    status::INVALID_ARGUMENT.0
                }
            }
            _ => status::INVALID_ARGUMENT.0,
        };
        put(params, base + 4, query_status);
    }
    status::OK
}

/// `_nv030300rm` (`st=0x82660`, closed 580.178.04 `nv-kernel.o_binary`): checks `multiGpuBoards[]`
/// at `.rodata+0x4c3d360..0x4c3d390` to report `NV2080_CTRL_GPU_INFO_INDEX_GEMINI_BOARD` (`0x22`).
/// Entry 0 (`[0x1789, 0x13bd, 0x13f2]` with `subVen = subDev = 0`) matches regardless of
/// subsystem IDs; entry 1 (`0x25b6`, sub `0x10de:0x14a9`) requires exact subsystem IDs.
pub const fn is_multi_gpu_board(pci_device_id: u32, pci_subsystem_id: u32) -> bool {
    let dev_id = (pci_device_id >> 16) as u16;
    let sub_ven = (pci_subsystem_id & 0xffff) as u16;
    let sub_dev = (pci_subsystem_id >> 16) as u16;
    matches!(dev_id, 0x1789 | 0x13bd | 0x13f2)
        || (dev_id == 0x25b6 && sub_ven == 0x10de && sub_dev == 0x14a9)
}

/// 0x20800102 `NV2080_CTRL_CMD_GPU_GET_INFO_V2` (`_nv057817rm` -> `_nv029324rm`, 564 bytes).
pub fn gpu_info_v2(params: &mut [u8]) -> NvStatus {
    gpu_info_v2_with_pdi_and_gemini(0x0000_d2c3_d23f_25ce, false, params)
}

/// GP100 GPU PDI from the two BAR0 words (in the 0x21000 fuse block) NVIDIA's 580.178.04
/// driver reads while answering `nvidia-smi -q` on a Tesla P100 PCIe 16 GB (mmiotrace):
/// 0x21344 is the low 32 bits, 0x21358 the high bits. `None` on a priv error or a lost device, and when the upper 16 bits of
/// 0x21358 are set, which was not observed (the PDI is then unknown).
pub fn gp100_pdi_from_fuses(low: u32, high: u32) -> Option<u64> {
    let bad = |w: u32| (w >> 20) == 0xbad || w == u32::MAX;
    if bad(low) || bad(high) || (high >> 16) != 0 {
        return None;
    }
    Some((u64::from(high) << 32) | u64::from(low))
}

/// 0x20800102 `NV2080_CTRL_CMD_GPU_GET_INFO_V2` with explicit 48-bit GPU PDI
/// (564 bytes = 70 entries in 580; 588 bytes = 73 entries in R620).
pub fn gpu_info_v2_with_pdi(pdi: u64, params: &mut [u8]) -> NvStatus {
    gpu_info_v2_with_pdi_and_gemini(pdi, false, params)
}

/// 0x20800102 `NV2080_CTRL_CMD_GPU_GET_INFO_V2` with explicit 48-bit GPU PDI and
/// `NV2080_CTRL_GPU_INFO_INDEX_GEMINI_BOARD` (`0x22`) flag from [`is_multi_gpu_board`].
pub fn gpu_info_v2_with_pdi_and_gemini(
    pdi: u64,
    gemini_board: bool,
    params: &mut [u8],
) -> NvStatus {
    gpu_info_v2_for_gpu(pdi, gemini_board, None, params)
}

fn gpu_info_v2_for_gpu(
    pdi: u64,
    gemini_board: bool,
    props: Option<&GpuProps>,
    params: &mut [u8],
) -> NvStatus {
    let max_count = params.len().saturating_sub(4) / 8;
    let count = get(params, 0) as usize;
    if count == 0 || count > max_count {
        return status::INVALID_ARGUMENT;
    }
    for i in 0..count {
        let idx = get(params, 4 + 8 * i) & 0x7fff_ffff;
        let val = match idx {
            // 0x3d DMABUF_CAPABILITY: nvdriver exports dma-bufs (NV_ESC_EXPORT_TO_DMABUF_FD),
            // as the kernel-side RM answers when the OS supports them.
            0x11 | 0x31 | 0x37 | 0x3d => 1,
            0x22 => u32::from(gemini_board),
            0x23 => pdi as u32,
            0x24 => (pdi >> 32) as u32,
            0x27 | 0x2a | 0x2d | 0x3a | 0x3b | 0x3c | 0x3e | 0x44 => 0,
            // _nv029324rm [D/E], COMPR_BIT_BACKING_COPY_TYPE. A virtual GPU
            // always uses a virtual copy, otherwise the memory manager decides.
            0x45 => {
                let Some(props) = props else {
                    return status::INVALID_ARGUMENT;
                };
                u32::from(props.is_virtual || props.use_virtual_copy_on_suspend)
            }
            // 0x48 GPU_CXL_DEVICE: added in R620 (588-byte / 73-entry layout); keep rejected on
            // 564-byte (580) and 580-byte (615) layouts while supporting R620-on-R580 588-byte blocks.
            0x48 if max_count >= 73 => 0,
            _ => return status::INVALID_ARGUMENT,
        };
        put(params, 8 + 8 * i, val);
    }
    status::OK
}

/// Validates the `{ NvU32 listSize; NvP64 listPtr; }` header (16 bytes) and `nested` buffer of
/// a deprecated v1 `{ index, data }` info-list control matching stock `CONVERT_TO_V2_EX` /
/// `ctrlparamAcquire` (`rmapi_deprecated_control.c:236-265` in 580.178.04 & 620.73.04) and
/// `rmapiParamsCopyIn` (`param_copy.c:207-216`):
/// - `params.len() < 16` -> `INVALID_PARAM_STRUCT`;
/// - `count == 0` -> `Ok(0)` without inspecting `listPtr` (passes on to V2's zero-count rule);
/// - `count > max` -> `OUT_OF_RANGE` (`0x5b`, checked before `listPtr`);
/// - `listPtr == 0` or `nested.len() < 8 * count` -> `INVALID_ARGUMENT` (`0x1f`).
pub fn v1_info_list_count(params: &[u8], nested: &[u8], max: usize) -> Result<usize, NvStatus> {
    if params.len() < 16 {
        return Err(status::INVALID_PARAM_STRUCT);
    }
    let count = get(params, 0) as usize;
    if count == 0 {
        return Ok(0);
    }
    if count > max {
        return Err(status::OUT_OF_RANGE);
    }
    let list_ptr = u64::from(get(params, 8)) | (u64::from(get(params, 12)) << 32);
    let needed = count.checked_mul(8);
    if list_ptr == 0 || needed.is_none_or(|n| nested.len() < n) {
        return Err(status::INVALID_ARGUMENT);
    }
    Ok(count)
}

/// Like [`v1_info_list_count`], but rejects `count == 0` with `NV_ERR_INVALID_ARGUMENT`
/// for info-list controls whose V2 path requires a non-empty list.
pub fn v1_info_list_nonzero_count(
    params: &[u8],
    nested: &[u8],
    max: usize,
) -> Result<usize, NvStatus> {
    match v1_info_list_count(params, nested, max)? {
        0 => Err(status::INVALID_ARGUMENT),
        n => Ok(n),
    }
}

/// Encodes `NV2080_CTRL_BUS_INFO_INDEX_PCIE_GEN_INFO` (`0x2d`) matching 580.178.04
/// `_nv017456rm`: bits `[23:20]` = GPU max gen - 1, `[19:16]` = current gen - 1,
/// `[15:12]` = GPU cap max gen - 1 (each nibble `0 = Gen1 .. 5 = Gen6`).
fn pcie_gen_info_from_caps(caps: cpu_rm_info::LinkCaps) -> Option<u32> {
    let gpu_max = caps.gpu & 0xf;
    let cur = (caps.gpu_ctrl_status >> 16) & 0xf;
    if !(1..=6).contains(&gpu_max) || !(1..=6).contains(&cur) {
        return None;
    }
    Some(((gpu_max - 1) << 20) | ((cur - 1) << 16) | ((gpu_max - 1) << 12))
}

fn bus_info_lookup(
    gpu_id: u32,
    family: Option<ArchFamily>,
    link_caps: Option<cpu_rm_info::LinkCaps>,
    idx: u32,
) -> Option<u32> {
    let domain = gpu_id >> 16;
    let bus = (gpu_id >> 8) & 0xff;
    let slot = gpu_id & 0xff;
    if let Some(caps) = link_caps {
        if cpu_rm_info::bus_info_needs_link_caps(idx) {
            return cpu_rm_info::bus_info(idx, caps);
        }
    }
    Some(match idx {
        0x0 => 3,           // PCIe
        0x2 => 0,           // CAPS
        0x3 => 0x0445_4103, // PCIE_GPU_LINK_CAPS
        0x6 => 0x057a_3903, // PCIE_DOWNSTREAM_LINK_CAPS
        0x7 => 0x1103_0100, // PCIE_GPU_LINK_CTRL_STATUS
        cpu_rm_info::BUS_INFO_INDEX_COHERENT_DMA_FLAGS
        | cpu_rm_info::BUS_INFO_INDEX_NONCOHERENT_DMA_FLAGS => {
            return cpu_rm_info::bus_info(idx, cpu_rm_info::LinkCaps::default());
        }
        0xf => bus,     // BUS_NUMBER
        0x10 => slot,   // DEVICE_NUMBER
        0x2c => domain, // DOMAIN_NUMBER
        0x2d => link_caps
            .and_then(pcie_gen_info_from_caps)
            .unwrap_or(0x0022_2000), // PCIE_GEN_INFO
        _ => return cpu_rm_info::bus_gart_info(idx, family),
    })
}

/// 0x20801823 `NV2080_CTRL_CMD_BUS_GET_INFO_V2` (`_nv057427rm` -> `_nv029319rm` [D], 420 bytes).
pub fn bus_info_v2(gpu_id: u32, params: &mut [u8]) -> NvStatus {
    bus_info_v2_for_family(gpu_id, None, None, params)
}

fn bus_info_v2_for_family(
    gpu_id: u32,
    family: Option<ArchFamily>,
    link_caps: Option<cpu_rm_info::LinkCaps>,
    params: &mut [u8],
) -> NvStatus {
    let count = get(params, 0) as usize;
    if count == 0 || count > BUS_INFO_MAX_LIST_SIZE || params.len() < 4 + 8 * count {
        return status::INVALID_ARGUMENT;
    }
    for i in 0..count {
        let idx = get(params, 4 + 8 * i);
        let Some(val) = bus_info_lookup(gpu_id, family, link_caps, idx) else {
            return status::INVALID_ARGUMENT;
        };
        put(params, 8 + 8 * i, val);
    }
    status::OK
}

/// Extract the checked nested output for a legacy NV0080 capability table.
fn legacy_caps_table<'a>(params: &[u8], nested: &'a mut [u8], size: usize) -> Option<&'a mut [u8]> {
    if params.len() != 16 || get(params, 0) != size as u32 || quad(params, 8) == 0 {
        return None;
    }
    nested.get_mut(..size)
}

/// 0x20801802 `NV2080_CTRL_CMD_BUS_GET_INFO` (v1 converter, 16-byte top params +
/// `count * 8` nested list of `(index, data)` pairs).
#[inline(never)]
pub fn bus_info_v1(gpu_id: u32, params: &[u8], nested: &mut [u8]) -> NvStatus {
    bus_info_v1_for_family(gpu_id, None, None, params, nested)
}

#[inline(never)]
fn bus_info_v1_for_family(
    gpu_id: u32,
    family: Option<ArchFamily>,
    link_caps: Option<cpu_rm_info::LinkCaps>,
    params: &[u8],
    nested: &mut [u8],
) -> NvStatus {
    let count = match v1_info_list_nonzero_count(params, nested, BUS_INFO_MAX_LIST_SIZE) {
        Ok(n) => n,
        Err(st) => return st,
    };
    for i in 0..count {
        let idx = get(nested, 8 * i);
        let Some(val) = bus_info_lookup(gpu_id, family, link_caps, idx) else {
            return status::NOT_SUPPORTED;
        };
        put(nested, 8 * i + 4, val);
    }
    status::OK
}

/// 0x20801303 `NV2080_CTRL_CMD_FB_GET_INFO_V2` (`_nv057667rm`, 1028 bytes).
pub fn fb_info_v2(bars: &PciBars, allocated_vram_bytes: u64, params: &mut [u8]) -> NvStatus {
    fb_info_v2_with_usable(bars, 0, allocated_vram_bytes, params)
}

/// 0x20801303 `NV2080_CTRL_CMD_FB_GET_INFO_V2` with explicit hardware-detected VRAM size
/// (for cards where BAR1 is smaller than total framebuffer size, e.g. PCIe V100-16GB).
/// Evaluates a single `NV2080_CTRL_FB_INFO` index entry shared by v1 (`0x2080_1301`) and
/// v2 (`0x2080_1303`) so both controls return identical values and statuses for every index.
#[allow(clippy::too_many_arguments)]
fn fb_info_index_val(
    ram_kib: u32,
    heap_kib: u32,
    free_kib: u32,
    heap_base_kib: u32,
    largest_free_kib: u32,
    largest_base_kib: u32,
    bar1_kib: u32,
    bar1_avail_kib: u32,
    bar1_max_contig_kib: u32,
    topology: Option<FbTopology>,
    cache_only_mode: Option<bool>,
    idx: u32,
) -> Result<u32, NvStatus> {
    let val = match idx {
        0x10 | 0x17 | 0x18 | 0x30 | 0x32 | 0x33 | 0x34 | 0x36 | 0x3a => 0,
        0x4 | 0x19 => match topology {
            Some(t) => t.fbp_count,
            None => return Err(status::NOT_SUPPORTED),
        },
        0x5 => bar1_kib,
        0x6 => match topology.and_then(|t| t.bank_swizzle_alignment) {
            Some(align) => align,
            None => return Err(status::NOT_SUPPORTED),
        },
        0x1d => bar1_avail_kib,
        0x1f => bar1_max_contig_kib,
        0x7 | 0x8 | 0x20 => ram_kib,
        0x9 => heap_kib,
        0xa => heap_kib.min(bar1_kib),
        0xb => match topology {
            Some(t) => t.bus_width,
            None => return Err(status::NOT_SUPPORTED),
        },
        0xd => match topology {
            Some(t) => t.ram_type,
            None => return Err(status::NOT_SUPPORTED),
        },
        0x11 => heap_base_kib,
        0x12 => largest_free_kib,
        0x13 => largest_base_kib,
        0x14 | 0x1a => match topology {
            Some(t) => t.fbp_mask,
            None => return Err(status::NOT_SUPPORTED),
        },
        0x16 => free_kib,
        0x1b => match topology {
            Some(t) => t.l2_size,
            None => return Err(status::NOT_SUPPORTED),
        },
        0x22 => match topology {
            Some(t) => t.ltc_count,
            None => return Err(status::NOT_SUPPORTED),
        },
        0x23 => match topology {
            Some(t) => t.lts_count,
            None => return Err(status::NOT_SUPPORTED),
        },
        // The geometry-only helpers have no OBJGPU to query.
        0x24 => u32::from(cache_only_mode.ok_or(status::INVALID_ARGUMENT)?),
        0x2b => match topology {
            Some(t) => t.ltc_mask,
            None => return Err(status::NOT_SUPPORTED),
        },
        0x3b => 0xffff_ffff,
        _ => return Err(status::INVALID_ARGUMENT),
    };
    Ok(val)
}

fn fb_topology_for_gpu(gpu: &GpuFacts, fb_geo: Option<FbGeometry>) -> Option<FbTopology> {
    if let Some(topo) = gpu.fb_topology {
        Some(topo)
    } else if gpu.is_ga10x() {
        // Without board-specific GPU/GSP topology (`gpu.fb_topology`), return `None`
        // (so topology queries return `NOT_SUPPORTED`) rather than guessing full-die defaults
        // for cut-down GA102/GA103/GA104/GA106/GA107 boards.
        None
    } else {
        let geo = fb_geo.unwrap_or_else(FbGeometry::gv100_default);
        Some(fb_topology_from_geometry(geo))
    }
}

pub fn fb_info_v2_with_usable(
    bars: &PciBars,
    usable_vram_bytes: u64,
    allocated_vram_bytes: u64,
    params: &mut [u8],
) -> NvStatus {
    fb_info_v2_with_heap(bars, usable_vram_bytes, None, allocated_vram_bytes, params)
}

fn fb_topology_from_geometry(geo: FbGeometry) -> FbTopology {
    let ltc_mask = if geo.ltc_count < 32 {
        (1u32 << geo.ltc_count) - 1
    } else {
        u32::MAX
    };
    FbTopology {
        bus_width: geo.bus_width,
        ram_type: geo.ram_type,
        fbp_count: geo.fbp_count,
        fbp_mask: geo.fbp_mask,
        ltc_count: geo.ltc_count,
        ltc_mask,
        lts_count: geo.lts_count,
        l2_size: geo.l2_cache_bytes,
        bank_swizzle_alignment: None,
    }
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn dispatch_fb_info<A: RmAlloc>(
    gpu: &GpuFacts,
    memory_table: &mut memory::Table<A>,
    os: &dyn OsMemory,
    engine: &mut dyn Engine,
    gpu_id: u32,
    method_id: u32,
    params: &mut [u8],
    nested: &mut [u8],
) -> NvStatus {
    let Some(bars) = &gpu.bars else {
        return status::NOT_SUPPORTED;
    };
    let (usable_vram, explicit_heap) = if gpu.vram_total_bytes != 0 {
        (
            gpu.vram_total_bytes,
            gpu.video
                .map(|v| v.last.saturating_sub(v.base).saturating_add(1)),
        )
    } else {
        (
            gpu.video
                .map_or(0, |v| v.last.saturating_add(1).saturating_add(0x2000_0000)),
            None,
        )
    };
    let stats = match gpu.video {
        Some(v) => memory_table
            .video_heap_stats_with_base_and_engine(
                engine,
                gpu_id,
                memory::Extent {
                    base: v.base,
                    last: v.last,
                },
            )
            .map(|(used, largest_sz, largest_base)| {
                (used, Some((v.base, largest_sz, largest_base)))
            }),
        None => memory_table
            .video_allocated_bytes_with_engine(engine, gpu_id)
            .map(|used| (used, None)),
    };
    match stats {
        Ok((used, heap_stats)) => {
            let bar1_stats = os.bar1_aperture_stats(gpu_id);
            if method_id == CMD_FB_INFO_V1 {
                fb_info_v1_with_stats(
                    bars,
                    fb_topology_for_gpu(gpu, gpu.fb_geo),
                    Some(gpu.props.cache_only_mode),
                    usable_vram,
                    explicit_heap,
                    used,
                    heap_stats,
                    bar1_stats,
                    params,
                    nested,
                )
            } else {
                fb_info_v2_for_gpu_with_explicit_heap_and_stats(
                    gpu,
                    bars,
                    gpu.fb_geo,
                    usable_vram,
                    explicit_heap,
                    used,
                    heap_stats,
                    bar1_stats,
                    params,
                )
            }
        }
        Err(st) => st,
    }
}

fn fb_info_bar1_kib(bars: &PciBars, bar1_stats: Option<(u64, u64)>) -> (u32, u32, u32) {
    let bar1_kib = if bars.bar1_size >= (1u64 << 20) {
        (bars.bar1_size >> 10) as u32
    } else {
        0x200_0000
    };
    let (avail_kib, max_contig_kib) = match bar1_stats {
        Some((avail_bytes, max_contig_bytes)) => (
            (avail_bytes >> 10).min(u64::from(bar1_kib)) as u32,
            (max_contig_bytes >> 10).min(u64::from(bar1_kib)) as u32,
        ),
        None => {
            let avail = bar1_kib.saturating_sub(2048);
            (avail, avail)
        }
    };
    (bar1_kib, avail_kib, max_contig_kib)
}

/// 0x20801303 `NV2080_CTRL_CMD_FB_GET_INFO_V2` with explicit effective total VRAM size and
/// optional client heap size (supporting sub-1 GiB `vram_limit_mb` caps where the reserved
/// top window scales below 512 MiB).
pub fn fb_info_v2_with_heap(
    bars: &PciBars,
    usable_vram_bytes: u64,
    explicit_heap_bytes: Option<u64>,
    allocated_vram_bytes: u64,
    params: &mut [u8],
) -> NvStatus {
    fb_info_v2_with_arch_heap_opt(
        bars,
        usable_vram_bytes,
        explicit_heap_bytes,
        allocated_vram_bytes,
        None,
        None,
        Some(fb_topology_from_geometry(FbGeometry::gv100_default())),
        None,
        params,
    )
}

/// Architecture-aware `0x20801303` handler using [`GpuFacts`] (GV100 HBM2 vs GA10x GDDR6).
pub fn fb_info_v2_for_gpu(
    gpu: &GpuFacts,
    bars: &PciBars,
    usable_vram_bytes: u64,
    allocated_vram_bytes: u64,
    params: &mut [u8],
) -> NvStatus {
    fb_info_v2_for_gpu_with_heap(
        gpu,
        bars,
        usable_vram_bytes,
        allocated_vram_bytes,
        None,
        params,
    )
}

/// Architecture-aware `0x20801303` handler with optional live heap scan `(heap_base, largest_free_bytes, largest_free_base)`.
pub fn fb_info_v2_for_gpu_with_heap(
    gpu: &GpuFacts,
    bars: &PciBars,
    usable_vram_bytes: u64,
    allocated_vram_bytes: u64,
    heap_stats: Option<(u64, u64, u64)>,
    params: &mut [u8],
) -> NvStatus {
    fb_info_v2_for_gpu_with_explicit_heap_and_stats(
        gpu,
        bars,
        gpu.fb_geo,
        usable_vram_bytes,
        None,
        allocated_vram_bytes,
        heap_stats,
        None,
        params,
    )
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn fb_info_v2_for_gpu_with_explicit_heap_and_stats(
    gpu: &GpuFacts,
    bars: &PciBars,
    fb_geo: Option<FbGeometry>,
    usable_vram_bytes: u64,
    explicit_heap_bytes: Option<u64>,
    allocated_vram_bytes: u64,
    heap_stats: Option<(u64, u64, u64)>,
    bar1_stats: Option<(u64, u64)>,
    params: &mut [u8],
) -> NvStatus {
    let topology = fb_topology_for_gpu(gpu, fb_geo);
    fb_info_v2_with_arch_heap_opt(
        bars,
        usable_vram_bytes,
        explicit_heap_bytes,
        allocated_vram_bytes,
        heap_stats,
        bar1_stats,
        topology,
        Some(gpu.props.cache_only_mode),
        params,
    )
}

struct FbInfoKib {
    ram_kib: u32,
    heap_kib: u32,
    free_kib: u32,
    heap_base_kib: u32,
    largest_free_kib: u32,
    largest_base_kib: u32,
    bar1_kib: u32,
    bar1_avail_kib: u32,
    bar1_max_contig_kib: u32,
}

/// KiB fields shared by the v1 and deprecated v2 `FB_GET_INFO` replies. Keeping
/// one computation is what makes `vram_clamp_single_source_agrees_across_fb_info_v2_and_vid_heap_info`
/// meaningful: both replies clamp and subtract the same numbers.
fn fb_info_kib(
    bars: &PciBars,
    usable_vram_bytes: u64,
    explicit_heap_bytes: Option<u64>,
    allocated_vram_bytes: u64,
    heap_stats: Option<(u64, u64, u64)>,
    bar1_stats: Option<(u64, u64)>,
) -> FbInfoKib {
    let ram_kib = if usable_vram_bytes >= (1u64 << 20) {
        (usable_vram_bytes >> 10).min(u64::from(u32::MAX)) as u32
    } else if bars.bar1_size >= (1u64 << 30) {
        (bars.bar1_size >> 10) as u32
    } else {
        0x200_0000 // 32 GiB in KiB
    };
    let heap_kib = match explicit_heap_bytes {
        Some(heap_bytes) => (heap_bytes >> 10).min(u64::from(ram_kib)) as u32,
        None => ram_kib.saturating_sub(0x4_4780),
    };
    let free_kib = heap_kib.saturating_sub((allocated_vram_bytes >> 10) as u32);
    let (heap_base_kib, largest_free_kib, largest_base_kib) = match heap_stats {
        Some((heap_base, largest_sz, largest_base)) => (
            (heap_base >> 10) as u32,
            (largest_sz >> 10).min(u64::from(free_kib)) as u32,
            (largest_base >> 10) as u32,
        ),
        None => (0, free_kib, 0),
    };
    let (bar1_kib, bar1_avail_kib, bar1_max_contig_kib) = fb_info_bar1_kib(bars, bar1_stats);
    FbInfoKib {
        ram_kib,
        heap_kib,
        free_kib,
        heap_base_kib,
        largest_free_kib,
        largest_base_kib,
        bar1_kib,
        bar1_avail_kib,
        bar1_max_contig_kib,
    }
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn fb_info_v2_with_arch_heap_opt(
    bars: &PciBars,
    usable_vram_bytes: u64,
    explicit_heap_bytes: Option<u64>,
    allocated_vram_bytes: u64,
    heap_stats: Option<(u64, u64, u64)>,
    bar1_stats: Option<(u64, u64)>,
    topology: Option<FbTopology>,
    cache_only_mode: Option<bool>,
    params: &mut [u8],
) -> NvStatus {
    let count = get(params, 0) as usize;
    if count == 0 || count > 128 {
        return status::INVALID_ARGUMENT;
    }
    let info = fb_info_kib(
        bars,
        usable_vram_bytes,
        explicit_heap_bytes,
        allocated_vram_bytes,
        heap_stats,
        bar1_stats,
    );
    let mut first_err: Option<NvStatus> = None;
    for i in 0..count {
        let idx = get(params, 4 + 8 * i);
        match fb_info_index_val(
            info.ram_kib,
            info.heap_kib,
            info.free_kib,
            info.heap_base_kib,
            info.largest_free_kib,
            info.largest_base_kib,
            info.bar1_kib,
            info.bar1_avail_kib,
            info.bar1_max_contig_kib,
            topology,
            cache_only_mode,
            idx,
        ) {
            Ok(val) => put(params, 8 + 8 * i, val),
            Err(st) => {
                if first_err.is_none() {
                    first_err = Some(st);
                }
            }
        }
    }
    first_err.unwrap_or(status::OK)
}

/// Deprecated v1 `NV2080_CTRL_CMD_FB_GET_INFO` (`0x2080_1301`, 16-byte params with
/// nested `NV2080_CTRL_FB_INFO` `{ index, data }` array).
pub fn fb_info_v1_with_usable(
    bars: &PciBars,
    usable_vram_bytes: u64,
    allocated_vram_bytes: u64,
    params: &[u8],
    nested: &mut [u8],
) -> NvStatus {
    fb_info_v1_with_stats(
        bars,
        Some(fb_topology_from_geometry(FbGeometry::gv100_default())),
        None,
        usable_vram_bytes,
        None,
        allocated_vram_bytes,
        None,
        None,
        params,
        nested,
    )
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn fb_info_v1_with_stats(
    bars: &PciBars,
    topology: Option<FbTopology>,
    cache_only_mode: Option<bool>,
    usable_vram_bytes: u64,
    explicit_heap_bytes: Option<u64>,
    allocated_vram_bytes: u64,
    heap_stats: Option<(u64, u64, u64)>,
    bar1_stats: Option<(u64, u64)>,
    params: &[u8],
    nested: &mut [u8],
) -> NvStatus {
    let count = match v1_info_list_nonzero_count(params, nested, FB_INFO_MAX_LIST_SIZE) {
        Ok(n) => n,
        Err(st) => return st,
    };
    let info = fb_info_kib(
        bars,
        usable_vram_bytes,
        explicit_heap_bytes,
        allocated_vram_bytes,
        heap_stats,
        bar1_stats,
    );
    let mut first_err: Option<NvStatus> = None;
    for i in 0..count {
        let idx = get(nested, 8 * i);
        match fb_info_index_val(
            info.ram_kib,
            info.heap_kib,
            info.free_kib,
            info.heap_base_kib,
            info.largest_free_kib,
            info.largest_base_kib,
            info.bar1_kib,
            info.bar1_avail_kib,
            info.bar1_max_contig_kib,
            topology,
            cache_only_mode,
            idx,
        ) {
            Ok(val) => put(nested, 4 + 8 * i, val),
            Err(st) => {
                if first_err.is_none() {
                    first_err = Some(st);
                }
            }
        }
    }
    first_err.unwrap_or(status::OK)
}

/// Patches `0x2080_1303` (`NV2080_CTRL_CMD_FB_GET_INFO_V2`) replies returned by GSP-RM so
/// `RAM_SIZE` (`0x07`) and `TOTAL_RAM_SIZE` (`0x08`) (clamped to `ram_cap_bytes` when
/// non-zero), `HEAP_SIZE` (`0x09`), `LARGEST_FREE_REGION_SIZE_KB` (`0x12`), and
/// `HEAP_FREE` (`0x16`) agree with the kernel-side capped client heap (`#174`, `#817`).
pub fn patch_fb_info_v2_gsp_reply(
    params: &mut [u8],
    ram_cap_bytes: u64,
    heap_total_bytes: u64,
    heap_free_bytes: u64,
    largest_free_bytes: u64,
) {
    if params.len() < 4 {
        return;
    }
    let count = (get(params, 0) as usize).min(128);
    if params.len() < 4 + count * 8 {
        return;
    }
    let ram_cap_kib = (ram_cap_bytes >> 10).min(u64::from(u32::MAX)) as u32;
    let total_kib = (heap_total_bytes >> 10).min(u64::from(u32::MAX)) as u32;
    let free_kib = (heap_free_bytes >> 10).min(u64::from(u32::MAX)) as u32;
    let largest_free_kib = (largest_free_bytes >> 10).min(u64::from(u32::MAX)) as u32;
    for i in 0..count {
        let idx = get(params, 4 + i * 8);
        match idx {
            0x07 | 0x08 if ram_cap_kib != 0 => {
                let gsp_ram_kib = get(params, 8 + i * 8);
                if gsp_ram_kib == 0 || gsp_ram_kib > ram_cap_kib {
                    put(params, 8 + i * 8, ram_cap_kib);
                }
            }
            0x09 => put(params, 8 + i * 8, total_kib),
            0x12 => put(params, 8 + i * 8, largest_free_kib),
            0x16 => put(params, 8 + i * 8, free_kib),
            _ => {}
        }
    }
}

/// Exact 580.178.04 `_nv048788rm` SHA-1 hardware GPU UUID from silicon fuses
/// (`0x2125c..0x21274`) + `PMC_BOOT_0 (0x0)` + `PMC_BOOT_42 (0xa00)`.
#[allow(clippy::too_many_arguments)]
pub fn compute_gpu_uuid_from_fuses(
    vendor: u32,
    fab: u32,
    lot0: u32,
    lot1: u32,
    wafer: u32,
    x: u32,
    y: u32,
    boot0: u32,
    boot42: u32,
) -> [u8; 16] {
    let lo = u64::from(vendor) | (u64::from(lot1) << 36) | (u64::from(lot0) << 4);
    let hi = (u64::from(wafer) << 6) | (u64::from(x) << 12) | u64::from(fab) | (u64::from(y) << 21);

    // 24-byte message packed into a single 64-byte SHA-1 block (big-endian words),
    // using a 16-word rolling schedule so LLVM emits zero memset/stack bloat.
    let z = core::hint::black_box(0u32);
    let mut w = [
        (lo as u32).swap_bytes(),
        ((lo >> 32) as u32).swap_bytes(),
        (hi as u32).swap_bytes(),
        ((hi >> 32) as u32).swap_bytes(),
        boot0.swap_bytes(),
        boot42.swap_bytes(),
        0x8000_0000,
        z,
        z,
        z,
        z,
        z,
        z,
        z,
        z,
        24 * 8,
    ];

    let mut a: u32 = 0x6745_2301;
    let mut b: u32 = 0xefcd_ab89;
    let mut c: u32 = 0x98ba_dcfe;
    let mut d: u32 = 0x1032_5476;
    let mut e: u32 = 0xc3d2_e1f0;
    let mut r = 0usize;
    while r < 80 {
        let wr = if r < 16 {
            w[r]
        } else {
            let v =
                (w[(r - 3) & 15] ^ w[(r - 8) & 15] ^ w[(r - 14) & 15] ^ w[r & 15]).rotate_left(1);
            w[r & 15] = v;
            v
        };
        let (f, k) = if r < 20 {
            ((b & c) | ((!b) & d), 0x5a82_7999u32)
        } else if r < 40 {
            (b ^ c ^ d, 0x6ed9_eba1u32)
        } else if r < 60 {
            ((b & c) | (b & d) | (c & d), 0x8f1b_bcdc_u32)
        } else {
            (b ^ c ^ d, 0xca62_c1d6u32)
        };
        let temp = a
            .rotate_left(5)
            .wrapping_add(f)
            .wrapping_add(e)
            .wrapping_add(k)
            .wrapping_add(wr);
        e = d;
        d = c;
        c = b.rotate_left(30);
        b = a;
        a = temp;
        r += 1;
    }
    let h0 = 0x6745_2301u32.wrapping_add(a).to_be_bytes();
    let h1 = 0xefcd_ab89u32.wrapping_add(b).to_be_bytes();
    let h2 = 0x98ba_dcfeu32.wrapping_add(c).to_be_bytes();
    let h3 = 0x1032_5476u32.wrapping_add(d).to_be_bytes();
    [
        h0[0], h0[1], h0[2], h0[3], h1[0], h1[1], h1[2], h1[3], h2[0], h2[1], h2[2], h2[3], h3[0],
        h3[1], h3[2], h3[3],
    ]
}

/// Reads the 9 silicon fuse + PMC boot registers through `read_word` and computes
/// the hardware GPU UUID only if every read succeeds and returns neither a PRI
/// `0xbad` error sentinel nor `u32::MAX` (bus loss).
///
/// Returning `None` leaves `GpuFacts::uuid` zeroed so `gpu_gid_info` and
/// `gpu_uuid_from_gpu_id` fall back to their per-`gpu_id` deterministic UUID instead
/// of publishing a colliding hash shared across GPUs with failed fuse reads.
pub fn try_compute_gpu_uuid_from_fuses<F>(mut read_word: F) -> Option<[u8; 16]>
where
    F: FnMut(u64) -> Option<u32>,
{
    const REGS: [u64; 9] = [
        0x2_125c, 0x2_1260, 0x2_1264, 0x2_1268, 0x2_126c, 0x2_1270, 0x2_1274, 0x0, 0xa00,
    ];
    let mut words = [core::hint::black_box(0u32); 9];
    let mut i = 0usize;
    while i < REGS.len() {
        let v = read_word(REGS[i])?;
        if (v >> 20) == 0xbad || v == u32::MAX {
            return None;
        }
        words[i] = v;
        i += 1;
    }
    Some(compute_gpu_uuid_from_fuses(
        words[0], words[1], words[2], words[3], words[4], words[5], words[6], words[7], words[8],
    ))
}

/// 0x2080014a `NV2080_CTRL_CMD_GPU_GET_GID_INFO` (`_nv057810rm` [D], 268 bytes).
pub fn gpu_gid_info(gpu_id: u32, gpu: &GpuFacts, params: &mut [u8]) -> NvStatus {
    let flags = get(params, 4);
    let uuid = if gpu.uuid != [0u8; 16] {
        gpu.uuid
    } else {
        let mut fallback = [0u8; 16];
        let w0 = gpu.pci_device_id ^ 0x5631_3030;
        let w1 = gpu.pci_subsystem_id ^ gpu.boot0;
        let w2 = gpu_id ^ 0x4e56_5253;
        let w3 = gpu.boot0.rotate_left(13) ^ gpu_id.rotate_right(5);
        fallback[0..4].copy_from_slice(&w0.to_le_bytes());
        fallback[4..8].copy_from_slice(&w1.to_le_bytes());
        fallback[8..12].copy_from_slice(&w2.to_le_bytes());
        fallback[12..16].copy_from_slice(&w3.to_le_bytes());
        fallback
    };
    for byte in &mut params[12..268] {
        *byte = core::hint::black_box(0);
    }
    if flags & 2 != 0 {
        put(params, 8, 16);
        for (i, &b) in uuid.iter().enumerate() {
            params[12 + i] = b;
        }
    } else {
        const HEX: &[u8; 16] = b"0123456789abcdef";
        let prefix = b"GPU-";
        let mut pos = 12usize;
        for &b in prefix {
            params[pos] = b;
            pos += 1;
        }
        for (i, &b) in uuid.iter().enumerate() {
            if matches!(i, 4 | 6 | 8 | 10) {
                params[pos] = b'-';
                pos += 1;
            }
            params[pos] = HEX[(b >> 4) as usize];
            params[pos + 1] = HEX[(b & 0xf) as usize];
            pos += 2;
        }
        params[pos] = 0;
        put(params, 8, (pos - 12 + 1) as u32);
    }
    status::OK
}

/// 0x20801201 `NV2080_CTRL_CMD_GR_GET_INFO` (`_nv058173rm` [D] -> `_nv013957rm` [D],
/// 58 GV100 entries observed [O] on Tesla V100-SXM2-32GB, derived from `GrFloorsweeping`).
/// Returns `(sms_per_tpc, sm_version)` for pre-GSP architectures (Maxwell/Pascal/Volta).
pub const fn gr_arch_sm_params(arch: [u32; 3]) -> (u32, u32) {
    match (arch[0], arch[1]) {
        (0x110, _) => (1, 0x500),   // GM10x (SM 5.0)
        (0x120, _) => (1, 0x502),   // GM20x (SM 5.2)
        (0x130, 0) => (1, 0x600),   // GP100 (SM 6.0)
        (0x130, _) => (1, 0x601),   // GP102..GP108 (SM 6.1)
        (0x150, 0xb) => (2, 0x702), // GV11B (Xavier, SM 7.2)
        _ => (2, 0x700),            // GV100 (SM 7.0)
    }
}

pub fn gr_info(fs: &GrFloorsweeping, params: &[u8], nested: &mut [u8]) -> NvStatus {
    gr_info_for_arch([0x140, 0, 0], fs, params, nested)
}

pub fn gr_info_for_arch(
    arch: [u32; 3],
    fs: &GrFloorsweeping,
    params: &[u8],
    nested: &mut [u8],
) -> NvStatus {
    let Some(entries) = gr_info_list(params, nested) else {
        return status::INVALID_ARGUMENT;
    };
    fill_gr_info(arch, fs, entries)
}

fn gr_info_list<'a>(params: &[u8], nested: &'a mut [u8]) -> Option<&'a mut [[u8; 8]]> {
    let count = get(params, 0) as usize;
    let list_ptr = quad(params, 8);
    // Under R580 (`gr_info_max_size() == 0x3a`), keep the native handler limited to 58 entries
    // (`0x00..=0x39`); R620-only indices (`0x3a..=0x3e`) are answered in `gsp_route` via
    // `r620::gr_info_fill_r620_only`. Under GMC/615, `gr_info_max_size()` is 0x3f.
    if list_ptr == 0 || count == 0 || count > crate::rmapi::abi::gr_info_max_size() {
        return None;
    }
    nested.as_chunks_mut::<8>().0.get_mut(..count)
}

/// GR info entries where GM107 differs from the GV100 values in `fill_gr_info`,
/// as stock 580.178.04 returns them on a GTX 850M (`10de:1391`).
const fn gm107_gr_info(idx: u32, sm_count: u32) -> Option<u32> {
    Some(match idx {
        0x00 | 0x14 | 0x1f | 0x20 | 0x2c..=0x2e => 1,
        0x15 | 0x1b | 0x1c | 0x25 => 2,
        0x17 => 5,
        0x19 => 4,
        0x1d => sm_count * 128,
        0x23 | 0x28 | 0x2b => 0,
        _ => return None,
    })
}

fn fill_gr_info(arch: [u32; 3], fs: &GrFloorsweeping, entries: &mut [[u8; 8]]) -> NvStatus {
    // Both pointer-based controls copy their temporary list back only after every index succeeds.
    if entries.iter().any(|entry| get(entry, 0) > 0x39) {
        return status::INVALID_ARGUMENT;
    }
    let gpc_count = fs.gpc_mask.count_ones();
    let mut tpc_count = 0u32;
    for &mask in fs.tpc_masks.iter().take(gpc_count as usize) {
        tpc_count += mask.count_ones();
    }
    let (sms_per_tpc, sm_version) = gr_arch_sm_params(arch);
    let sm_count = tpc_count * sms_per_tpc;
    for entry in entries {
        let idx = get(entry, 0);
        let val: u32 = match idx {
            0x00 => 0x8,
            0x03 => 0x200,
            0x05 => 0x10,
            0x07 => gpc_count,
            0x08 => sm_count,
            0x09 => tpc_count,
            0x0c => sm_version,
            0x0d => 0x40,
            0x0e => 0x20,
            0x0f | 0x10 => 0xa0,
            0x11 | 0x12 => 0x20,
            0x14 => 0x6,
            0x15 | 0x19 | 0x1f | 0x2a => 0x8,
            0x16 => 0x4,
            0x17 => 0x7,
            0x18 | 0x1a | 0x35 => 0x1,
            0x1b | 0x25 => 0x10,
            0x1c | 0x1e => 0x3,
            0x1d => sm_count * 64,
            0x20 | 0x28 | 0x2b | 0x2d => 0x2,
            0x23 => sm_count * 8,
            0x2c | 0x2e => 0x40,
            0x34 => 0xf,
            _ => 0,
        };
        let val = match (arch, gm107_gr_info(idx, sm_count)) {
            ([0x110, 7, _], Some(gm107)) => gm107,
            _ => val,
        };
        put(entry, 4, val);
    }
    status::OK
}

/// `NV0080_CTRL_GR_CAPS_TBL_SIZE`.
pub const GR_CAPS_TBL_SIZE: usize = 23;

/// Bits every pre-GSP chip gets from the stock 580.196.07 caps builder `_nv032912rm` [A] (reached
/// through the physical `0x20800a20`, `_nv057941rm`): the unconditional bits plus the two
/// properties every Maxwell, Pascal and Volta chip has (Graphics `0x159b`: byte 21 bit 7; the GR
/// engine's `0x1b1`, set by `_nv005794rm` for every ChipHal index 24..35: byte 20 bit 2).
const GR_CAPS_PRE_GSP: [u8; GR_CAPS_TBL_SIZE] = [
    0xb0, 0x22, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x10, 0x00, 0x08, 0x00, 0x10,
    0x10, 0x00, 0x00, 0x00, 0x04, 0x80, 0x00,
];

/// Pre-GSP GR caps table (`0x801102`, `0x801109`, `0x20801227`) of a Maxwell or Pascal chip
/// (`Some` profile) or of GV100 (`None`). On top of `GR_CAPS_PRE_GSP`:
/// - chip bits [A]: Graphics properties that the NVOC initializer `_nv005781rm` sets per ChipHal
///   index (`0x158f`: byte 12 bit 0; `0x15a1`/`0x15aa`/`0x15a9`/`0x15b7`/`0x15be`/`0x15bf`: byte
///   20; `0x15b8`/`0x15b9`: byte 21), read by emulating the initializer for every index;
/// - platform bits: `_nv033667rm` sets `0x158b` (byte 1 bit 6) unless the GPU platform property
///   `0x542b` is set, then `0x1589`/`0x158a` (byte 1 bits 2, 3); `0x542d` sets byte 18 bit 7.
///
/// [O] Stock tables match on a GTX 850M (GM107, 580.196.11) and a GTX 1060 3GB (GP106, 580.196.07;
/// both with the platform properties clear), and on GV100, whose bytes 1 and 18 are what the
/// builder gives with `0x542b`/`0x542d` set
/// (reports/native-hello-original-580/rea-ioctl-nested-single-gpu.json).
/// The other chips are derived only; runtime writers of `0x15a0` (`_nv041978rm`) and `0x18e0`
/// (`_nv031721rm`) were not traced.
fn pre_gsp_gr_caps(
    chip: Option<&crate::gpu::legacy_hal::chip::ChipProfile>,
) -> [u8; GR_CAPS_TBL_SIZE] {
    use crate::gpu::legacy_hal::chip::ChipId;
    // (byte, bits) pairs.
    let bits: &[(usize, u8)] = match chip.map(|profile| profile.id) {
        Some(ChipId::Gm107 | ChipId::Gm108) => &[(1, 0x40), (20, 0x18)],
        Some(ChipId::Gm200 | ChipId::Gm204 | ChipId::Gm206) => &[(1, 0x40), (12, 0x01), (20, 0x01)],
        Some(ChipId::Gp100) => &[(1, 0x40), (12, 0x01), (20, 0xe0)],
        Some(ChipId::Gp102 | ChipId::Gp104 | ChipId::Gp106) => &[(1, 0x40), (12, 0x01), (21, 0x03)],
        Some(ChipId::Gp107 | ChipId::Gp108) => &[(1, 0x40), (12, 0x01), (21, 0x02)],
        None => &[(1, 0x0c), (12, 0x01), (18, 0x80)],
    };
    let mut caps = GR_CAPS_PRE_GSP;
    for &(byte, mask) in bits {
        caps[byte] |= mask;
    }
    caps
}

/// Per-bit rule of the stock merge `_nv013959rm` [A] (580.196.07): the GET_CAPS handlers merge a
/// GPU's table into one already populated (V2 `bCapsPopulated`, or the next GPU of a V1 loop).
/// A bit in `GR_CAPS_MERGE_AND` stays set only if the GPU has it, a bit in `GR_CAPS_MERGE_OR` is
/// set if the GPU has it, every other bit is kept. Read by emulating the merge with all-zero and
/// all-one inputs; [O] it reproduces stock's GTX 1060 answers for four populated input patterns.
const GR_CAPS_MERGE_AND: [u8; GR_CAPS_TBL_SIZE] = [
    0xb4, 0x6e, 0x00, 0x00, 0x00, 0x00, 0x40, 0x41, 0x00, 0x00, 0x00, 0x00, 0x01, 0x80, 0x00, 0x10,
    0x00, 0x00, 0x01, 0x10, 0x04, 0x08, 0x00,
];
const GR_CAPS_MERGE_OR: [u8; GR_CAPS_TBL_SIZE] = [
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x10, 0x00, 0x00, 0x00, 0x00,
    0x10, 0x46, 0x7e, 0xe7, 0xfb, 0x57, 0x07,
];

fn gr_caps_merge(table: &mut [u8], caps: &[u8; GR_CAPS_TBL_SIZE]) {
    for (i, byte) in table.iter_mut().take(GR_CAPS_TBL_SIZE).enumerate() {
        *byte = *byte & (!GR_CAPS_MERGE_AND[i] | caps[i]) | caps[i] & GR_CAPS_MERGE_OR[i];
    }
}

/// 0x801102 `NV0080_CTRL_CMD_GR_GET_CAPS` (16 bytes, table behind `capsTbl`): a null table or a
/// `capsTblSize` other than 23 is INVALID_ARGUMENT before anything else (580.196.07 `_nv022239rm`
/// [A][O]); then `ready` (OK, or the status of a GPU without graphics static info); then the copy.
fn gr_caps_v1(
    params: &[u8],
    nested: &mut [u8],
    ready: NvStatus,
    caps: &[u8; GR_CAPS_TBL_SIZE],
) -> NvStatus {
    let Some(table) = legacy_caps_table(params, nested, GR_CAPS_TBL_SIZE) else {
        return status::INVALID_ARGUMENT;
    };
    if ready != status::OK {
        return ready;
    }
    crate::le::idx::copy(table, caps);
    status::OK
}

/// 0x20801227 `NV2080_CTRL_CMD_GR_GET_CAPS_V2` (`_nv058160rm` [D], 48 bytes).
pub fn gr_caps_v2(table: &[u8; GR_CAPS_TBL_SIZE], params: &mut [u8]) -> NvStatus {
    crate::le::idx::copy(params, table);
    params[0x28] = 1;
    status::OK
}

/// Maxwell/Pascal `0x801109` / `0x20801227` (580.196.07 `_nv022238rm` / `_nv058167rm` [A][O]):
/// copies the table, or merges it into a table the caller marked populated (`params[0x28]`).
fn gr_caps_v2_pre_gsp(table: &[u8; GR_CAPS_TBL_SIZE], params: &mut [u8]) -> NvStatus {
    if params[0x28] == 0 {
        return gr_caps_v2(table, params);
    }
    gr_caps_merge(params, table);
    status::OK
}

/// 0x2080121b `NV2080_CTRL_CMD_GR_GET_GLOBAL_SM_ORDER` (`_nv058169rm` [D], 9240 bytes):
/// round-robin across active GPCs and their active TPCs, `sms_per_tpc` SMs per TPC, 9 x u16 per SM.
pub fn gr_global_sm_order(fs: &GrFloorsweeping, params: &mut [u8]) -> NvStatus {
    gr_global_sm_order_for_arch([0x140, 0, 0], fs, params)
}

pub fn gr_global_sm_order_for_arch(
    arch: [u32; 3],
    fs: &GrFloorsweeping,
    params: &mut [u8],
) -> NvStatus {
    // 580.178.04: 9,240 bytes = 512 * 18 B (`0x2400`) + `numSmCount`/`numTpc` at `0x2400`.
    // R620 620.73.04: 10,264 bytes = 512 * 20 B (`0x2800`) + `numSmCount`/`numTpc` at `0x2800`.
    if params.len() < 9240 {
        return status::INVALID_PARAM_STRUCT;
    }
    clear(params);
    let (entry_stride, tail_offset) = if params.len() >= 10_264 {
        (20usize, 0x2800usize)
    } else {
        (18usize, 0x2400usize)
    };
    let (sms_per_tpc, _) = gr_arch_sm_params(arch);
    let gpc_count = (fs.gpc_mask.count_ones() as usize).min(fs.tpc_masks.len());
    let mut num_tpc = 0u16;
    let mut num_sm = 0u16;
    let mut tpc_round = 0u32;
    loop {
        let mut any = false;
        for (gpc, &mask) in fs.tpc_masks.iter().enumerate().take(gpc_count) {
            let mut seen = 0u32;
            let mut found_tpc = None;
            for bit in 0..32u32 {
                if mask & (1u32 << bit) != 0 {
                    if seen == tpc_round {
                        found_tpc = Some(bit as u16);
                        break;
                    }
                    seen += 1;
                }
            }
            if let Some(tpc_id) = found_tpc {
                any = true;
                for sm_in_tpc in 0..(sms_per_tpc as u16) {
                    if num_sm >= 0x200 {
                        break;
                    }
                    let base = usize::from(num_sm) * entry_stride;
                    let words: [u16; 9] = [gpc as u16, tpc_id, sm_in_tpc, num_tpc, 0, 0, 0, 0, 0];
                    for (w_idx, &w) in words.iter().enumerate() {
                        let lo = (w & 0xff) as u8;
                        let hi = (w >> 8) as u8;
                        params[base + 2 * w_idx] = lo;
                        params[base + 2 * w_idx + 1] = hi;
                    }
                    num_sm += 1;
                }
                num_tpc += 1;
            }
        }
        if !any {
            break;
        }
        tpc_round += 1;
    }
    params[tail_offset] = (num_sm & 0xff) as u8;
    params[tail_offset + 1] = (num_sm >> 8) as u8;
    params[tail_offset + 2] = (num_tpc & 0xff) as u8;
    params[tail_offset + 3] = (num_tpc >> 8) as u8;
    status::OK
}

/// 0x20802a0a `NV2080_CTRL_CMD_CE_GET_ALL_CAPS` (`_nv057478rm`, 136 bytes).
///
/// Matches GV100 PCE-LCE auto-config table (`DAT_00f8f4a0` in `_nv039739rm`):
/// - 0 active NVLink links (`active_nvlink_mask == 0`, e.g. single-GPU VFIO / PCIe):
///   `presentMask = 0x0f` (CE0..CE3 -> 2 GRCE + 2 async CE -> `async_engine_count = 2`).
/// - Active NVLink links (`active_nvlink_mask != 0`, e.g. 8-GPU SXM2):
///   `presentMask = 0xff` (CE0..CE7 -> 2 GRCE + 6 async CE -> `async_engine_count = 6`).
pub fn ce_all_caps(active_nvlink_mask: u32, params: &mut [u8]) -> NvStatus {
    clear(params);
    const GV100_CE_CAPS: [u16; 8] = [
        0x01e3, 0x01e3, 0x03e4, 0x03e8, 0x01f2, 0x01f2, 0x03f0, 0x03f0,
    ];
    let (ce_count, present_mask): (usize, u8) = if active_nvlink_mask != 0 {
        (8, 0xff)
    } else {
        (4, 0x0f)
    };
    for (i, &cap) in GV100_CE_CAPS[..ce_count].iter().enumerate() {
        if 2 * i + 1 < params.len() {
            params[2 * i] = (cap & 0xff) as u8;
            params[2 * i + 1] = (cap >> 8) as u8;
        }
    }
    if params.len() >= 0x84 {
        params[0x80] = present_mask;
    }
    status::OK
}

/// Device-aware `0x20802a0a` (`NV2080_CTRL_CMD_CE_GET_ALL_CAPS`, 136 bytes).
///
/// Physical `Tesla P40` (`10de:1b38`, `GP102` PCIe-only, `active_nvlink_mask == 0`):
/// `[A]` `_nv018882rm` (`0x16d969 -> 0x16d9e0/0x16d9ea`, `OBJCE+0x45e == 0`) sets both
/// `0x0100` and `0x0200`, while `_nv039699rm` (`0x179fc4`, `KernelNvlink == NULL`) skips
/// `0x04`/`0x08`, yielding `GRCE0/1 = 0x03e3` (shared) / `0x03e1` (unshared) and async
/// `CE2/CE3 = 0x03e0` (`[O]` stock `580.178.04` on `10de:1b38`: `e303 e303 e003 e003`,
/// `present = 0x0f`). All other GPUs delegate to [`ce_all_caps_for_arch`].
pub fn ce_all_caps_for_gpu(
    arch: [u32; 3],
    pci_device_id: u32,
    active_nvlink_mask: u32,
    mapping: &CeMapping,
    params: &mut [u8],
) -> NvStatus {
    if arch[0] == 0x130
        && arch[1] == 2
        && (pci_device_id >> 16) == 0x1b38
        && active_nvlink_mask == 0
    {
        clear(params);
        let mut present = (!mapping.stubbed()) & 0x0f;
        if present == 0 {
            present = 0x0f;
        }
        for lce in 0..4usize {
            if (present >> lce) & 1 == 0 {
                continue;
            }
            let cap: u16 = match lce {
                0 | 1 => {
                    if mapping.grce_shared(lce) {
                        0x03e3
                    } else {
                        0x03e1
                    }
                }
                _ => 0x03e0,
            };
            if 2 * lce + 1 < params.len() {
                params[2 * lce] = (cap & 0xff) as u8;
                params[2 * lce + 1] = (cap >> 8) as u8;
            }
        }
        if params.len() >= 0x84 {
            params[0x80] = present as u8;
        }
        return status::OK;
    }
    ce_all_caps_for_arch(arch, active_nvlink_mask, mapping, params)
}

/// Architecture-aware `0x20802a0a` (`NV2080_CTRL_CMD_CE_GET_ALL_CAPS`, 136 bytes):
/// - Maxwell (`0x110`/`0x120`): matches stock 580.178.04 `NV2080_CTRL_CE_CAPS` (no
///   `BL_SIZE_GT_64K`): async CE = `0x0360` (`SYSMEM | P2P | NONPIPELINED_BL | PIPELINED_BL`),
///   GRCE (CE2) = `0x0361` (`GRCE | 0x0360`), `present` from `mapping` (`0x05` on GM10x/GM206,
///   `0x07` on GM200/GM204; verified against bare-metal Tesla M10 recording in #245).
/// - Pascal (`0x130`): `BL_SIZE_GT_64K` (`0x80`) supported; GRCE0/1 = `0x01e3` (shared) or
///   `0x01e1`, async CE2 = `0x03e4` (`SYSMEM_READ`), async CE3 = `0x03e8` (`SYSMEM_WRITE`),
///   GP100 NVLink CEs 4..5 = `0x03f0`, `present` from `mapping` (#177).
///   For physical `Tesla P40` (`10de:1b38`, `GP102` PCIe-only), use [`ce_all_caps_for_gpu`].
/// - Volta (`0x140`, GV100) and default: delegates verbatim to [`ce_all_caps`].
pub fn ce_all_caps_for_arch(
    arch: [u32; 3],
    active_nvlink_mask: u32,
    mapping: &CeMapping,
    params: &mut [u8],
) -> NvStatus {
    match arch[0] {
        0x110 | 0x120 => {
            clear(params);
            let mut present = (!mapping.stubbed()) & 0x07;
            if present == 0 {
                present = if arch[0] == 0x110 || arch[1] == 6 {
                    0x05
                } else {
                    0x07
                };
            }
            // Maxwell: CE0 (and CE1 on GM200/GM204) are async CEs; CE2 is GRCE.
            for lce in 0..3usize {
                if (present >> lce) & 1 == 0 {
                    continue;
                }
                let cap: u16 = if lce == 2 { 0x0361 } else { 0x0360 };
                if 2 * lce + 1 < params.len() {
                    params[2 * lce] = (cap & 0xff) as u8;
                    params[2 * lce + 1] = (cap >> 8) as u8;
                }
            }
            if params.len() >= 0x84 {
                params[0x80] = present as u8;
            }
            status::OK
        }
        0x130 => {
            clear(params);
            let max_lce: usize = if arch[1] == 0 {
                6
            } else if arch[1] <= 6 {
                4
            } else {
                3
            };
            let max_mask: u32 = (1u32 << max_lce) - 1;
            let mut present = (!mapping.stubbed()) & max_mask;
            if present == 0 {
                present = if arch[1] >= 7 { 0x05 } else { 0x0f };
            }
            for lce in 0..max_lce {
                if (present >> lce) & 1 == 0 {
                    continue;
                }
                let cap: u16 = if arch[1] == 0 && active_nvlink_mask == 0 {
                    // GP100 PCIe (verified on 2x Tesla P100-PCIE-16GB stock 580.178.04, #286):
                    // CE0=0x0364 (SYSMEM_READ), CE1=0x0368 (SYSMEM_WRITE), CE2=0x0361 (GRCE),
                    // no BL_SIZE_GT_64K (0x80) bit.
                    match lce {
                        0 => 0x0364,
                        1 => 0x0368,
                        2 => {
                            if mapping.grce_shared(2) {
                                0x0363
                            } else {
                                0x0361
                            }
                        }
                        _ => 0x0360,
                    }
                } else {
                    match lce {
                        0 | 1 => {
                            if mapping.grce_shared(lce) {
                                0x01e3
                            } else {
                                0x01e1
                            }
                        }
                        2 => 0x03e4,
                        3 => 0x03e8,
                        _ => {
                            if active_nvlink_mask != 0 {
                                0x03f0
                            } else {
                                0x03e0
                            }
                        }
                    }
                };
                if 2 * lce + 1 < params.len() {
                    params[2 * lce] = (cap & 0xff) as u8;
                    params[2 * lce + 1] = (cap >> 8) as u8;
                }
            }
            if params.len() >= 0x84 {
                params[0x80] = present as u8;
            }
            status::OK
        }
        0x150 => {
            clear(params);
            let mut present = (!mapping.stubbed()) & 0x0f;
            if present == 0 {
                present = 0x0f;
            }
            for lce in 0..4usize {
                if (present >> lce) & 1 == 0 {
                    continue;
                }
                let cap: u16 = match lce {
                    0 | 1 => {
                        if mapping.grce_shared(lce) {
                            0x01e3
                        } else {
                            0x01e1
                        }
                    }
                    2 => 0x03e4,
                    _ => 0x03e8,
                };
                if 2 * lce + 1 < params.len() {
                    params[2 * lce] = (cap & 0xff) as u8;
                    params[2 * lce + 1] = (cap >> 8) as u8;
                }
            }
            if params.len() >= 0x84 {
                params[0x80] = present as u8;
            }
            status::OK
        }
        0x140 => {
            clear(params);
            let (present, words) = gv100_ce_caps(active_nvlink_mask, mapping);
            for (lce, &cap) in words.iter().enumerate() {
                if (present >> lce) & 1 != 0 && 2 * lce + 1 < params.len() {
                    params[2 * lce] = (cap & 0xff) as u8;
                    params[2 * lce + 1] = (cap >> 8) as u8;
                }
            }
            if params.len() >= 0x84 {
                params[0x80] = present;
            }
            status::OK
        }
        _ => ce_all_caps(active_nvlink_mask, params),
    }
}

/// GV100 `NV2080_CTRL_CMD_CE_GET_ALL_CAPS` facts: the present mask and the cap word of each
/// LCE `0..8` (zero for an LCE not present), derived from the programmed `CeMapping`
/// (`_nv018882rm` + `_nv039741rm`) so topologies with fewer than 8 LCEs (4-GPU NV2 `0x7f`,
/// dual-V100 NV6 `0x3f`, dual-V100 NV2 `0x1f`, PCIe `0x0f`) never advertise stubbed 0-PCE
/// LCEs (#486) and unshared 2-PCE P2P LCEs report `0x03f0` instead of `SHARED` `0x01f2`.
/// [`ce_all_caps_for_arch`] writes these as the control's bytes; the UVM copy-engine caps
/// reply (`query_copy_engines_caps_with_rm_into`) reads the same words.
pub fn gv100_ce_caps(active_nvlink_mask: u32, mapping: &CeMapping) -> (u8, [u16; 8]) {
    let max_mask: u32 = if active_nvlink_mask != 0 { 0xff } else { 0x0f };
    let mut present = (!mapping.stubbed()) & max_mask;
    if present == 0 {
        present = max_mask;
    }
    let mut words = [0u16; 8];
    for (lce, word) in words.iter_mut().enumerate() {
        if (present >> lce) & 1 == 0 {
            continue;
        }
        let shared = mapping.is_lce_shared(lce);
        let pce_count = mapping.pce_mask_for_lce(lce).count_ones();
        let bl_bits: u16 = if !shared {
            0x0300
        } else {
            let pipelined = if pce_count <= 2 { 0x0100 } else { 0 };
            let nonpipelined = if pce_count == 1 { 0x0200 } else { 0 };
            pipelined | nonpipelined
        };
        let role_bits: u16 = match lce {
            0 | 1 => 0x0001,
            2 => 0x0004,
            3 => 0x0008,
            _ => {
                if active_nvlink_mask != 0 {
                    0x0010
                } else {
                    0
                }
            }
        };
        *word = 0x00e0 | bl_bits | role_bits | if shared { 0x0002 } else { 0 };
    }
    (present as u8, words)
}

/// 0x20808159 (332 bytes, closed-only): a count of 1..=41 followed by (index, value)
/// pairs; each value becomes the byte GPU+0x6d66+index. A count outside the range, or any
/// index of 41 or more, is INVALID_ARGUMENT and nothing reaches the caller.
pub fn byte_table(gpu: &GpuProps, params: &mut [u8]) -> NvStatus {
    let count = get(params, 0) as usize;
    if count == 0 || count > BYTE_TABLE_ENTRIES {
        return status::INVALID_ARGUMENT;
    }
    if (0..count).any(|entry| get(params, 4 + 8 * entry) as usize >= BYTE_TABLE_ENTRIES) {
        return status::INVALID_ARGUMENT;
    }
    for entry in 0..count {
        let index = get(params, 4 + 8 * entry) as usize;
        put(params, 8 + 8 * entry, u32::from(gpu.byte_table[index]));
    }
    status::OK
}

/// 0xcb330101 `NV_CONF_COMPUTE_CTRL_CMD_SYSTEM_GET_CAPABILITIES` (6 bytes). Byte 0 is the
/// CPU capability; bytes 1..=5 come from the GPU manager's confidential-computing
/// capabilities, which stay clear without a ConfidentialCompute engine (a GV100 has none).
pub fn cc_capabilities(system: &SystemProps, params: &mut [u8]) -> NvStatus {
    let [enabled, a5, a7, a8] = system.cc;
    clear(params);
    params[0] = match (enabled, a5, a7, a8) {
        (false, ..) => 0,
        (true, true, ..) => 3,
        (true, false, true, _) => 4,
        (true, false, false, true) => 2,
        (true, false, false, false) => 1,
    };
    status::OK
}

/// 0x20800145: the client takes the compute-mode reservation of the GPU.
pub fn acquire_reservation(gpu: &mut GpuProps, client: u32) -> NvStatus {
    match gpu.compute_mode_rules {
        0 => {}
        2 => return status::STATE_IN_USE,
        _ if gpu.compute_reservation != 0 => return status::STATE_IN_USE,
        _ => {}
    }
    gpu.compute_reservation = client;
    status::OK
}

/// 0x20800146: only the holder can release.
pub fn release_reservation(gpu: &mut GpuProps, client: u32) -> NvStatus {
    if gpu.compute_reservation == client {
        gpu.compute_reservation = 0;
        status::OK
    } else {
        status::STATE_IN_USE
    }
}

/// 0x800292 `NV0080_CTRL_CMD_GPU_GET_CLASSLIST_V2` (804 bytes): the handler stores the
/// capacity 200 in the count word, then `gpuGetClassList` writes the classes and the count.
/// With more classes than the capacity the status is 0x3a and the count word keeps 200.
pub fn class_list(stage: Stage, params: &mut [u8]) -> NvStatus {
    class_list_for_arch([0x140, 0, 0], stage, params)
}

pub fn class_list_for_arch(arch: [u32; 3], stage: Stage, params: &mut [u8]) -> NvStatus {
    put(params, 0, class_db::CLASS_LIST_CAPACITY);
    let (head, list) = params.split_at_mut(4);
    match class_db::class_list_for_arch(arch, stage, class_db::CLASS_LIST_CAPACITY, list) {
        Ok(count) => {
            head.copy_from_slice(&count.to_le_bytes());
            status::OK
        }
        Err(status) => status,
    }
}

/// 0x801402 `NV0080_CTRL_CMD_HOST_GET_CAPS_V2` (3 bytes) of a one-GPU device.
pub fn host_caps(system: &SystemProps, gpu: &GpuProps, params: &mut [u8]) -> NvStatus {
    params[..kernel_bus::HOST_CAPS_BYTES]
        .copy_from_slice(&kernel_bus::host_caps(&system.chipset, gpu.byte_93f));
    status::OK
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    /// `instance` is the device instance.
    Device,
    /// `instance` is the subdevice instance.
    Subdevice,
    BinaryApi,
    /// 0x2 (`NV01_CONTEXT_DMA`); `instance` holds the backing `hMemory` handle.
    ContextDma,
    /// 0x00da (`NV_SEMAPHORE_SURFACE`); `instance` holds the `SemSurfEntry::id` (0 if unbound).
    SemaphoreSurface,
    ConfidentialCompute,
    MpsCompute,
    /// `0xc639` (`AMPERE_SMC_CONFIG_SESSION`) or `0xc640` (`AMPERE_SMC_MONITOR_SESSION`);
    /// its retained `/dev/nvidia-caps` descriptor token lives in `cap_sessions`.
    SmcSession,
    /// 0x90f1; its state is in the space table.
    VaSpace,
    /// 0x503c; its registrations are in the P2P table.
    ThirdPartyP2p,
    /// 0x503b (`NV50_P2P`); its GPU pair is in the P2P link table.
    P2p,
    /// 0x40, 0x3e, 0x50a0 or 0x71; its state is in the memory table.
    Memory,
    /// 0xa06c, 0x9067, 0xc36f, 0xc3c0 and 0xc3b5; their state is in the channel table.
    ChannelGroup,
    ContextShare,
    Channel,
    EngineObject,
    /// 0x79; its registration is in the event table.
    Event,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Entry {
    pub client: u32,
    pub handle: u32,
    pub parent: u32,
    pub kind: Kind,
    /// GPU id of the GPU the object is bound to; 0 for objects without one.
    pub gpu_id: u32,
    pub instance: u32,
    /// GPU instance the control cache files this object's replies under: the original
    /// records it when a device or a subdevice is allocated and drops it at their release.
    pub cache_instance: Option<u8>,
    /// RC watchdog requests of a subdevice (Subdevice +0x689..+0x68b).
    pub watchdog: Requests,
    /// Per-subdevice held counts for `0x20808163`/`0x20808164` resource locks (reclaimed on destruct).
    pub resource_locks: [u32; 3],
    /// VA mode of a device (`NV_DEVICE_ALLOCATION_VAMODE_*`).
    pub va_mode: u32,
    /// A device made without VA flags and sizes: its default address space is the plain one.
    pub va_plain: bool,
    /// The selected default VA space has the geometry of `VaSpace::DEVICE_DEFAULT`.
    /// Retrying page-table allocations in system memory changes placement only.
    pub default_va_geometry: bool,
    /// `0x2` (`NV01_CONTEXT_DMA`) byte offset and limit within the backing memory object.
    pub dma_offset: u64,
    pub dma_limit: u64,
    /// Device default VA space root page directory (for split-VAS GSP-RM `hVASpace == 0`).
    pub default_pdb: Option<PageDir>,
    /// Unique VA-space identity for this Device's default VA space.
    pub default_space_id: u64,
    /// Byte offset, limit and flags for `0x0002` (`NV01_CONTEXT_DMA`,
    /// `NV_CONTEXT_DMA_ALLOCATION_PARAMS` +0x04/+0x10/+0x18); 0 for all other object kinds.
    pub ctxdma_flags: u32,
    pub ctxdma_offset: u64,
    pub ctxdma_limit: u64,
    /// True for BAR0 register-window objects that also implement `INotifier` (e.g. NvDisplay
    /// Core/Window/WindowImm/CursorImm channels `0xc*7d`/`0xc*7e`/`0xc*7b`/`0xc*7a`), allowing
    /// `NV01_EVENT_KERNEL_CALLBACK_EX` (`0x7e`) flip/awaken callbacks to bind to them.
    pub is_notifier: bool,
}

/// Address spaces and ThirdPartyP2P objects a node can hold; a full table answers
/// INSUFFICIENT_RESOURCES where the original would allocate.
pub const VA_SPACES: usize = 256;
pub const P2P_OBJECTS: usize = 8;
pub const P2P_LINKS: usize = 32;

/// What a clean scrub grant does with a compressible PTE kind.
/// Physical CE memset does not clear the compression bit cache. Until a virtual `0x09`
/// scrub exists, `COMPR_REQUIRED` fails closed and `COMPR_ANY` downgrades without a VRAM write.
enum ComprPolicy {
    Reject,
    Downgrade,
    Keep,
}

fn clean_grant_compr(pte_kind: u8, compr_req: u32) -> ComprPolicy {
    if !matches!(pte_kind, 0x08..=0x0e) {
        return ComprPolicy::Keep;
    }
    if compr_req == 1 {
        ComprPolicy::Reject
    } else {
        ComprPolicy::Downgrade
    }
}

/// Rewrites `reply` to the uncompressed kind. Does not touch VRAM.
fn downgrade_compressible(reply: &mut [u8]) -> u8 {
    let alloc_kind = get(reply, 4);
    let out_attr = get(reply, 24) & !(3 << 12);
    let pte_kind = choose_turing_vram_kind(alloc_kind, out_attr);
    put(reply, 24, out_attr);
    put(reply, 32, u32::from(pte_kind));
    let out_attr2 = get(reply, 28);
    if out_attr2 & 0x2_0000 == 0 {
        put(reply, 28, (out_attr2 & !3) | 1);
    }
    pte_kind
}

#[cfg(test)]
mod compr_policy {
    use super::{clean_grant_compr, ComprPolicy};

    #[test]
    fn required_compressible_kind_fails_closed() {
        assert!(matches!(clean_grant_compr(0x08, 1), ComprPolicy::Reject));
        assert!(matches!(clean_grant_compr(0x0e, 1), ComprPolicy::Reject));
    }

    #[test]
    fn optional_compressible_kind_downgrades() {
        assert!(matches!(clean_grant_compr(0x09, 0), ComprPolicy::Downgrade));
        assert!(matches!(clean_grant_compr(0x09, 2), ComprPolicy::Downgrade));
    }

    #[test]
    fn uncompressed_kind_is_left_alone() {
        assert!(matches!(clean_grant_compr(0x06, 1), ComprPolicy::Keep));
        assert!(matches!(clean_grant_compr(0x00, 0), ComprPolicy::Keep));
    }
}

/// Selects the uncompressed Turing+ MMU v2 PTE kind matching 580.196.07
/// `memmgrChooseKind_TU102` (`0x23d030`) / `memmgrChooseKindZ_TU102` (`0x23cf50`):
/// depth/stencil (`alloc_kind` 1 | 16) uses the Z-kind table; all non-depth VRAM uses
/// `0x06` (`NV_MMU_PTE_KIND_GENERIC_MEMORY`).
pub(crate) fn choose_turing_vram_kind(alloc_kind: u32, attr: u32) -> u8 {
    if matches!(alloc_kind, 1 | 16) {
        let depth = attr & 0x7;
        let zs_packing = ((attr >> 19) & 0x7) as usize;
        let z_float = (attr & 0x4_0000) != 0;
        let zk = if depth == 1 && zs_packing == 0 {
            0x02u8 // NV_MMU_PTE_KIND_S8
        } else if z_float {
            match zs_packing {
                2 => 0x06, // NV_MMU_PTE_KIND_GENERIC_MEMORY (ZF32)
                5 => 0x04, // NV_MMU_PTE_KIND_ZF32_X24S8
                _ => 0x07, // NV_MMU_PTE_KIND_INVALID
            }
        } else {
            const Z_KIND_FIXED: [u8; 8] = [0x05, 0x03, 0x07, 0x05, 0x03, 0x07, 0x07, 0x01];
            Z_KIND_FIXED[zs_packing]
        };
        if zk == 0x07 {
            0x06
        } else {
            zk
        }
    } else {
        0x06
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct P2pLinkEntry {
    client: u32,
    handle: u32,
    gpu_a: u32,
    gpu_b: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct SpaceEntry {
    client: u32,
    handle: u32,
    /// Shared identity across original and `NV_ESC_RM_DUP_OBJECT` handles to the same VA space.
    space_id: u64,
    space: Constructed,
    /// The page directory the owner of an externally owned space registered.
    directory: Option<PageDir>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct P2pEntry {
    client: u32,
    handle: u32,
    state: P2p,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct CapSession {
    client: u32,
    handle: u32,
    class: u32,
    token: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DmaMapRecord {
    pub client: u32,
    pub dma: u32,
    pub memory: u32,
    pub resolved_mem: u32,
    pub gpu: u32,
    pub space_pdb: u64,
    /// Monotonic owning VA-space identity (`SpaceEntry::space_id` or `Entry::default_space_id`,
    /// `0` when untracked) so a `pending_cleanup` record can never unmap a recycled root page
    /// belonging to another client.
    pub space_id: u64,
    pub va: u64,
    pub size: u64,
    pub phys_gpu: u32,
    pub phys_size: u64,
    pub phys_backing: Option<Backing>,
    pub pending_cleanup: bool,
    pub hw_mapped: bool,
    /// Memory Mapper reservation or recovery record. `hw_mapped` marks the pin handoff.
    pub mem_mapper_cleanup: bool,
    /// True when `dma` is a `FLAG_SPARSE` virtual allocation (so freeing backing memory while
    /// `dma` remains live restores sparse PTEs).
    pub dma_sparse: bool,
}

/// Returns `true` if `rec` belongs to the same hardware address space as `(gpu, space_pdb, space_id)`.
/// On GV100's shared default root (`space_pdb == 0`), all clients on the same GPU share one
/// physical page directory; for explicit/SplitVAS roots (`space_pdb != 0`), distinct nonzero
/// `space_id`s cannot refer to the same address space even if the root page was recycled.
fn dma_record_matches_space(rec: &DmaMapRecord, gpu: u32, space_pdb: u64, space_id: u64) -> bool {
    if rec.gpu != gpu || rec.space_pdb != space_pdb {
        return false;
    }
    if space_pdb != 0 && space_id != 0 && rec.space_id != 0 {
        rec.space_id == space_id
    } else {
        true
    }
}

/// The lowest slot of `entries` holding `(client, handle)` matching `pred`, found through an
/// active `index`. The index chains newest first; taking the lowest slot keeps the
/// inactive-index scan's answer when a key is held twice (a native FD import over a forwarded
/// Device mirror's handle).
fn lowest_indexed_slot_where<const N: usize, A: RmAlloc>(
    entries: &Slab<Entry, N, A>,
    index: &HandleIndex<A>,
    client: u32,
    handle: u32,
    mut pred: impl FnMut(&Entry) -> bool,
) -> Option<usize> {
    let mut lowest: Option<usize> = None;
    index.find(client, handle, |slot| {
        if entries
            .get(slot)
            .is_some_and(|e| e.client == client && e.handle == handle && pred(&e))
        {
            lowest = Some(lowest.map_or(slot, |l| l.min(slot)));
        }
        false
    });
    lowest
}

fn lowest_indexed_slot<const N: usize, A: RmAlloc>(
    entries: &Slab<Entry, N, A>,
    index: &HandleIndex<A>,
    client: u32,
    handle: u32,
) -> Option<usize> {
    lowest_indexed_slot_where(entries, index, client, handle, |_| true)
}

/// Pushes occupied extents of `dma_maps` matching `(gpu, space_pdb, space_id)` (when `match_space`
/// is true) and/or `(client, dma)` (when `client_dma` is `Some`) using O(1) hash indices instead
/// of scanning all cross-process DMA mappings.
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn push_matching_dma_maps_in<A: RmAlloc>(
    dma_maps: &Slab<DmaMapRecord, 0, A>,
    dma_maps_live: usize,
    dma_maps_by_sid: &HandleIndex<A>,
    dma_maps_sid_live: usize,
    dma_maps_by_pdb: &HandleIndex<A>,
    dma_maps_pdb_live: usize,
    dma_maps_by_dma: &HandleIndex<A>,
    dma_maps_dma_live: usize,
    dma_maps_nosid_pdb_live: usize,
    match_space: bool,
    gpu: u32,
    space_pdb: u64,
    space_id: u64,
    client_dma: Option<(u32, u32)>,
    push: &mut dyn FnMut(memory::Extent) -> bool,
) -> bool {
    if dma_maps_live == 0 {
        return true;
    }
    let indices_ready = (dma_maps_sid_live == 0 || dma_maps_by_sid.is_active())
        && (dma_maps_pdb_live == 0 || dma_maps_by_pdb.is_active())
        && (dma_maps_dma_live == 0 || dma_maps_by_dma.is_active());
    if !indices_ready {
        for rec in dma_maps.iter().flatten() {
            if rec.size == 0 {
                continue;
            }
            let hit = (match_space && dma_record_matches_space(rec, gpu, space_pdb, space_id))
                || client_dma.is_some_and(|(c, d)| rec.client == c && rec.dma == d);
            if hit
                && !push(memory::Extent {
                    base: rec.va,
                    last: rec.va.saturating_add(rec.size - 1),
                })
            {
                return false;
            }
        }
        return true;
    }
    if match_space {
        if space_pdb != 0 && space_id != 0 {
            if dma_maps_sid_live > 0 {
                let (sk0, sk1) = memory::space_sid_key(gpu, space_id);
                if dma_maps_by_sid
                    .find(sk0, sk1, |idx| {
                        if let Some(rec) = dma_maps[idx] {
                            if rec.size != 0
                                && dma_record_matches_space(&rec, gpu, space_pdb, space_id)
                            {
                                return !push(memory::Extent {
                                    base: rec.va,
                                    last: rec.va.saturating_add(rec.size - 1),
                                });
                            }
                        }
                        false
                    })
                    .is_some()
                {
                    return false;
                }
            }
            if dma_maps_nosid_pdb_live > 0 && dma_maps_pdb_live > 0 {
                let (pk0, pk1) = memory::space_pdb_key(gpu, space_pdb);
                if dma_maps_by_pdb
                    .find(pk0, pk1, |idx| {
                        if let Some(rec) = dma_maps[idx] {
                            if rec.size != 0
                                && rec.space_id == 0
                                && dma_record_matches_space(&rec, gpu, space_pdb, space_id)
                            {
                                return !push(memory::Extent {
                                    base: rec.va,
                                    last: rec.va.saturating_add(rec.size - 1),
                                });
                            }
                        }
                        false
                    })
                    .is_some()
                {
                    return false;
                }
            }
        } else if dma_maps_pdb_live > 0 {
            let (pk0, pk1) = memory::space_pdb_key(gpu, space_pdb);
            if dma_maps_by_pdb
                .find(pk0, pk1, |idx| {
                    if let Some(rec) = dma_maps[idx] {
                        if rec.size != 0 && dma_record_matches_space(&rec, gpu, space_pdb, space_id)
                        {
                            return !push(memory::Extent {
                                base: rec.va,
                                last: rec.va.saturating_add(rec.size - 1),
                            });
                        }
                    }
                    false
                })
                .is_some()
            {
                return false;
            }
        }
    }
    if let Some((client, dma)) = client_dma {
        if dma_maps_dma_live > 0 {
            if dma_maps_by_dma
                .find(client, dma, |idx| {
                    if let Some(rec) = dma_maps[idx] {
                        if rec.size != 0
                            && rec.client == client
                            && rec.dma == dma
                            && !(match_space
                                && dma_record_matches_space(&rec, gpu, space_pdb, space_id))
                        {
                            return !push(memory::Extent {
                                base: rec.va,
                                last: rec.va.saturating_add(rec.size - 1),
                            });
                        }
                    }
                    false
                })
                .is_some()
            {
                return false;
            }
        }
    }
    true
}

/// Resolves `(gpu, is_explicit_new, space_pdb, space_id)` for a virtual object or DMA mapping
/// `(obj_client, obj_handle, obj_gpu, owner)` using O(1) hash indices over `spaces` and `entries`.
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn resolve_hw_root_in<const N: usize, A: RmAlloc>(
    spaces: &Slab<SpaceEntry, 0, A>,
    space_index: &HandleIndex<A>,
    spaces_live: usize,
    entries: &Slab<Entry, N, A>,
    entry_index: &HandleIndex<A>,
    device_by_client_index: &HandleIndex<A>,
    devices_live: usize,
    obj_client: u32,
    obj_handle: u32,
    obj_gpu: u32,
    owner: u32,
    fallback_client_device: Option<(u32, Entry)>,
) -> Option<(u32, bool, u64, u64)> {
    if obj_client == 0 {
        return None;
    }
    // Called once per live VA range by the VA allocators: look up through the hash index, as
    // `entry_slot` does, and scan only while it is inactive.
    let entry = |h: u32| -> Option<Entry> {
        if h == 0 {
            return None;
        }
        if entry_index.is_active() {
            return entries.get(lowest_indexed_slot(entries, entry_index, obj_client, h)?);
        }
        entries
            .iter()
            .flatten()
            .find(|e| e.client == obj_client && e.handle == h)
            .copied()
    };
    let find_ancestor_device = |h: u32| -> Option<Entry> {
        if h == 0 {
            return None;
        }
        let mut cur_h = h;
        for _ in 0..8 {
            let e = entry(cur_h)?;
            if e.kind == Kind::Device {
                return Some(e);
            }
            cur_h = e.parent;
        }
        None
    };
    if owner != 0 {
        if spaces_live == 0 {
            return None;
        }
        let space_entry = if space_index.is_active() {
            let slot = space_index.find(obj_client, owner, |slot| {
                spaces[slot].is_some_and(|e| e.client == obj_client && e.handle == owner)
            })?;
            spaces[slot]?
        } else {
            *spaces
                .iter()
                .flatten()
                .find(|e| e.client == obj_client && e.handle == owner)?
        };
        let dev = find_ancestor_device(owner).or_else(|| find_ancestor_device(obj_handle));
        let gpu = if obj_gpu != 0 {
            obj_gpu
        } else {
            entry(owner)
                .filter(|e| e.gpu_id != 0)
                .map(|e| e.gpu_id)
                .or_else(|| dev.map(|d| d.gpu_id))
                .unwrap_or(0)
        };
        let is_explicit_new = matches!(space_entry.space, Constructed::New(_));
        let pdb = if let Some(dir) = space_entry.directory {
            dir.address
        } else if !is_explicit_new {
            dev.and_then(|d| d.default_pdb).map_or(0, |d| d.address)
        } else {
            0
        };
        return Some((gpu, is_explicit_new, pdb, space_entry.space_id));
    }
    let dev = find_ancestor_device(obj_handle).or_else(|| {
        if let Some((fc, fdev)) = fallback_client_device {
            if obj_client == fc && (obj_gpu == 0 || fdev.gpu_id == obj_gpu) {
                return Some(fdev);
            }
        }
        if devices_live == 0 {
            return None;
        }
        if device_by_client_index.is_active() {
            let mut lowest: Option<usize> = None;
            device_by_client_index.find(obj_client, 0, |slot| {
                if entries.get(slot).is_some_and(|e| {
                    e.client == obj_client
                        && e.kind == Kind::Device
                        && (obj_gpu == 0 || e.gpu_id == obj_gpu)
                        && e.default_space_id != 0
                }) {
                    lowest = Some(lowest.map_or(slot, |l| l.min(slot)));
                }
                false
            });
            entries.get(lowest?)
        } else {
            entries
                .iter()
                .flatten()
                .find(|e| {
                    e.client == obj_client
                        && e.kind == Kind::Device
                        && (obj_gpu == 0 || e.gpu_id == obj_gpu)
                        && e.default_space_id != 0
                })
                .copied()
        }
    });
    let gpu = if obj_gpu != 0 {
        obj_gpu
    } else {
        dev.map_or(0, |d| d.gpu_id)
    };
    let pdb = dev.and_then(|d| d.default_pdb).map_or(0, |d| d.address);
    let sid = dev.map_or(0, |d| d.default_space_id);
    Some((gpu, false, pdb, sid))
}

/// Returns `true` when two resolved address-space descriptors share the same hardware page-table
/// root on the same GPU:
/// - Matching nonzero `space_id`s always share a root.
/// - Unbound explicit `Constructed::New` SplitVASes (`pdb == 0`) are independent address spaces
///   and never collide with the shared native default root (`pdb == 0`) or with each other.
/// - Otherwise delegates to [`memory::hw_space_matches`], so all Devices using the shared native
///   default root (`pdb == 0`) share one root while independent SplitVAS roots (`pdb != 0`)
///   remain isolated.
#[allow(clippy::too_many_arguments)]
fn hw_root_matches(
    a_gpu: u32,
    a_explicit_new: bool,
    a_pdb: u64,
    a_sid: u64,
    b_gpu: u32,
    b_explicit_new: bool,
    b_pdb: u64,
    b_sid: u64,
) -> bool {
    memory::virt_root_matches(
        a_gpu,
        a_explicit_new,
        a_pdb,
        a_sid,
        b_gpu,
        b_explicit_new,
        b_pdb,
        b_sid,
    )
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct UserSharedDataPoll {
    pub client: u32,
    pub handle: u32,
    pub gpu_id: u32,
    pub polled_data_mask: u64,
}

/// Shared backing state of an `NV_SEMAPHORE_SURFACE` (`0x00da`) across `DUP_OBJ` aliases.
/// Backing `memory::Object` descriptors live in `GpuClasses::memory` under `(0, sem_pin)`
/// and `(0, max_pin)` so `has_backing_ref()` keeps them alive without copying large structs.
/// Layout matches `subdeviceCtrlCmdGbGetSemaphoreSurfaceLayout_IMPL` (`0x2080_1352`):
/// stride `0x20`, monitored fence threshold at `+0x10`, maxSubmitted at `+0x18`.
pub const SEMSURF_STRIDE: u64 = 0x20;
pub const SEMSURF_MONITORED_FENCE_OFF: u64 = 0x10;
pub const SEMSURF_MAX_SUBMITTED_OFF: u64 = 0x18;

#[derive(Clone, Copy, Debug)]
pub struct SemSurfEntry {
    pub id: u32,
    pub refcount: u32,
    pub gpu: u32,
    pub sem_pin: u32,
    pub max_pin: u32,
    pub same_as_sem: bool,
    pub is_64bit: bool,
    pub monitored_fence: bool,
}

/// Registered waiter on an `NV_SEMAPHORE_SURFACE` (`0x00da`) slot
/// (`NV_SEMAPHORE_SURFACE_CTRL_CMD_REGISTER_WAITER` `0x00da_0003` /
/// `NV_SEMAPHORE_SURFACE_CTRL_CMD_UNREGISTER_WAITER` `0x00da_0005`, matching
/// 580.178.04 `semsurfCtrlCmd{Register,Unregister}Waiter_IMPL`).
#[derive(Clone, Copy, Debug)]
pub struct SemSurfWaiter {
    pub semsurf_id: u32,
    pub gpu: u32,
    pub client: u32,
    pub handle: u32,
    pub index: u64,
    pub wait_val: u64,
    pub new_val: u64,
    pub notify_handle: u64,
    pub callback_fn: u64,
    pub callback_arg: u64,
    pub os_record: u64,
    /// Set by [`GpuClasses::add_semsurf_waiter`]: higher in a waiter that was registered later.
    pub order: u64,
    pub threshold_pending: bool,
}

/// Notification emitted when a [`SemSurfWaiter`] is satisfied (`cur >= wait_val`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FiredSemWaiter {
    pub gpu: u32,
    pub client: u32,
    pub handle: u32,
    pub callback_fn: u64,
    pub callback_arg: u64,
    pub os_file: u64,
}

/// Hash buckets tracking active (`!pending_cleanup`) `dma_maps` references per `(client, handle)`
/// so `Bound::destruct` skips scanning `dma_maps` in O(1) for unrelated handles even when other
/// clients hold live DMA mappings.
const DMA_MAP_REF_BUCKETS: usize = 1024;

static SEMSURF_WAITER_ORDER: core::sync::atomic::AtomicU64 = core::sync::atomic::AtomicU64::new(1);

/// Allocates the next globally monotonic semaphore-surface waiter registration order.
/// Shared between RM's `GpuClasses::semsurf_waiters` and the kernel lock-decoupled fast
/// waiter table so duplicate-key `UNREGISTER_WAITER` removes the oldest waiter across both.
#[inline]
pub fn next_semsurf_waiter_order() -> u64 {
    SEMSURF_WAITER_ORDER.fetch_add(1, core::sync::atomic::Ordering::Relaxed)
}

/// State of the GPU-bound objects, beside the resource server's handle database.
pub struct GpuClasses<const N: usize, A: RmAlloc = DefaultAlloc> {
    entries: Slab<Entry, N, A>,
    /// O(1) chained hash index over `entries` keyed by `(client, handle)`.
    entry_index: HandleIndex<A>,
    /// O(1) chained hash index over `Kind::Device` entries keyed by `(client, 0)`.
    device_by_client_index: HandleIndex<A>,
    devices_live: usize,
    entry_ids: ObjectIdentities<A>,
    spaces: Slab<SpaceEntry, 0, A>,
    /// O(1) chained hash index over `spaces` keyed by `(client, handle)`.
    space_index: HandleIndex<A>,
    spaces_live: usize,
    next_space_id: u64,
    p2p: Slab<P2pEntry, 0, A>,
    p2p_live: usize,
    p2p_links: Slab<P2pLinkEntry, 0, A>,
    p2p_links_live: usize,
    dma_maps: Slab<DmaMapRecord, 0, A>,
    dma_maps_live: usize,
    dma_maps_pending: usize,
    dma_map_ref_buckets: DynVec<u32, A>,
    dma_map_refs_disabled: bool,
    /// O(1) chained hash index over `dma_maps` with `space_id != 0`, keyed by `(gpu, space_id)`.
    dma_maps_by_sid: HandleIndex<A>,
    dma_maps_sid_live: usize,
    /// O(1) chained hash index over `dma_maps` keyed by `(gpu, space_pdb)`.
    dma_maps_by_pdb: HandleIndex<A>,
    dma_maps_pdb_live: usize,
    /// O(1) chained hash index over `dma_maps` with `client != 0 && dma != 0`, keyed by `(client, dma)`.
    dma_maps_by_dma: HandleIndex<A>,
    dma_maps_dma_live: usize,
    /// Count of live `dma_maps` with `space_pdb != 0 && space_id == 0`.
    dma_maps_nosid_pdb_live: usize,
    user_shared_data_polls: Slab<UserSharedDataPoll, 0, A>,
    user_shared_data_polls_live: usize,
    cap_sessions: Slab<CapSession, 0, A>,
    semsurfs: Slab<SemSurfEntry, 0, A>,
    semsurf_waiters: Slab<SemSurfWaiter, 0, A>,
    next_semsurf_id: u32,
    /// Memory objects and their CPU mappings (`rmapi::memory`).
    pub memory: memory::Table<A>,
    /// Channel groups, context shares, channels and engine objects (`rmapi::channel`).
    pub channels: channel::Table<A>,
    /// OS event records and registered events (`rmapi::event`).
    pub events: event::Table<A>,
    /// RM User Shared Data buffers of GPUs run by GSP-RM 615 and the `0xde` objects mapping them (`rmapi::rusd`).
    pub rusd: rusd::Table<A>,
    /// Handles in the order the server destroyed them (the oracle comparison reads it).
    #[cfg(test)]
    pub destroyed: std::vec::Vec<u32>,
    /// Test-only fault injector simulating `dma_maps.ensure_slot()` OOM in `record_dma_map`.
    #[cfg(test)]
    pub fail_dma_map_record: bool,
    /// Test-only fault injector: [`Self::insert`] fails with `INSUFFICIENT_RESOURCES`.
    #[cfg(test)]
    pub fail_entry_insert: bool,
    /// Test-only counter incremented at entry to [`Self::alloc_dma_va`].
    #[cfg(test)]
    pub alloc_dma_va_calls: usize,
}

impl<const N: usize, A: RmAlloc> Default for GpuClasses<N, A> {
    fn default() -> Self {
        Self::new()
    }
}

// The pre-Turing scrub fixtures pass the region without an architecture flag.
#[cfg(test)]
impl<'a> From<&'a VideoRegion> for (&'a VideoRegion, bool) {
    fn from(region: &'a VideoRegion) -> Self {
        (region, false)
    }
}

impl<const N: usize, A: RmAlloc> GpuClasses<N, A> {
    /// Allocates video memory and zeroes every extent before anyone can map it: class 0x40
    /// and the modeset scanout fallback (which user space maps through a DRM GEM object).
    /// A failed scrub drops the grant; nothing was recorded yet.
    pub fn alloc_scrubbed_video<'a>(
        &mut self,
        engine: &mut dyn Engine,
        gpu: u32,
        reply: &mut [u8],
        target: impl Into<(&'a VideoRegion, bool)>,
    ) -> Result<memory::Video, NvStatus> {
        let (region, turing_plus) = target.into();
        let compr_req = (get(reply, 24) >> 12) & 3;
        let mut granted = self.memory.video_alloc_for_arch_with_engine(
            engine,
            gpu,
            reply,
            region,
            turing_plus,
        )?;
        let mut pte_kind = granted.pte_kind;
        let channels = &self.channels;
        let mut scrub_res = self.memory.visit_video_extents(
            granted.offset,
            granted.size,
            granted.scatter_id,
            |ext| {
                let len = ext.last.saturating_sub(ext.base).saturating_add(1);
                let st = engine.scrub_video_memory_for_kind(gpu, ext.base, len, pte_kind, channels);
                if st == status::OK {
                    Ok(())
                } else {
                    Err(st)
                }
            },
        );
        // Optional compression (`COMPR_ANY` / `DISABLE_PLC_ANY`, i.e. `compr_req != 1`):
        // when the engine cannot perform compression-aware scrubbing (`NOT_SUPPORTED`),
        // fall back to the matching uncompressed Turing+ kind, clear the granted compression
        // and ZBC flags in `reply`, and scrub with the uncompressed kind.
        // `COMPR_REQUIRED` (`compr_req == 1`) continues to fail closed.
        if scrub_res == Err(status::NOT_SUPPORTED)
            && matches!(pte_kind, 0x08..=0x0e)
            && compr_req != 1
        {
            let alloc_kind = get(reply, 4);
            let out_attr = get(reply, 24) & !(3 << 12);
            pte_kind = choose_turing_vram_kind(alloc_kind, out_attr);
            reply[24..28].copy_from_slice(&out_attr.to_le_bytes());
            reply[32..36].copy_from_slice(&u32::from(pte_kind).to_le_bytes());
            let out_attr2 = get(reply, 28);
            if out_attr2 & 0x2_0000 == 0 {
                let updated_attr2 = (out_attr2 & !3) | 1; // NVOS32_ATTR2_ZBC_PREFER_NO_ZBC
                reply[28..32].copy_from_slice(&updated_attr2.to_le_bytes());
            }
            scrub_res = self.memory.visit_video_extents(
                granted.offset,
                granted.size,
                granted.scatter_id,
                |ext| {
                    let len = ext.last.saturating_sub(ext.base).saturating_add(1);
                    let st =
                        engine.scrub_video_memory_for_kind(gpu, ext.base, len, pte_kind, channels);
                    if st == status::OK {
                        Ok(())
                    } else {
                        Err(st)
                    }
                },
            );
        }
        if let Err(scrub_status) = scrub_res {
            self.memory.free_scatter_id(granted.scatter_id);
            return Err(scrub_status);
        }
        granted.pte_kind = pte_kind;
        Ok(granted)
    }

    pub const fn new() -> Self {
        Self {
            entries: Slab::new(),
            entry_index: HandleIndex::new(),
            device_by_client_index: HandleIndex::new(),
            devices_live: 0,
            entry_ids: ObjectIdentities::new(),
            spaces: Slab::new(),
            space_index: HandleIndex::new(),
            spaces_live: 0,
            next_space_id: 1,
            p2p: Slab::new(),
            p2p_live: 0,
            p2p_links: Slab::new(),
            p2p_links_live: 0,
            dma_maps: Slab::new(),
            dma_maps_live: 0,
            dma_maps_pending: 0,
            dma_map_ref_buckets: DynVec::new(),
            dma_map_refs_disabled: false,
            dma_maps_by_sid: HandleIndex::new(),
            dma_maps_sid_live: 0,
            dma_maps_by_pdb: HandleIndex::new(),
            dma_maps_pdb_live: 0,
            dma_maps_by_dma: HandleIndex::new(),
            dma_maps_dma_live: 0,
            dma_maps_nosid_pdb_live: 0,
            user_shared_data_polls: Slab::new(),
            user_shared_data_polls_live: 0,
            cap_sessions: Slab::new(),
            semsurfs: Slab::new(),
            semsurf_waiters: Slab::new(),
            next_semsurf_id: 1,
            memory: memory::Table::new(),
            channels: channel::Table::new_in(),
            events: event::Table::new(),
            rusd: rusd::Table::new(),
            #[cfg(test)]
            destroyed: std::vec::Vec::new(),
            #[cfg(test)]
            fail_dma_map_record: false,
            #[cfg(test)]
            fail_entry_insert: false,
            #[cfg(test)]
            alloc_dma_va_calls: 0,
        }
    }
    pub fn alloc_space_id(&mut self) -> u64 {
        let id = self.next_space_id;
        self.next_space_id = self.next_space_id.wrapping_add(1).max(1);
        id
    }
    pub fn find_semsurf(&self, id: u32) -> Option<SemSurfEntry> {
        if id == 0 {
            return None;
        }
        self.semsurfs.iter().flatten().find(|s| s.id == id).copied()
    }
    pub fn inc_semsurf_ref(&mut self, id: u32) {
        if id == 0 {
            return;
        }
        if let Some(s) = self.semsurfs.iter_mut().flatten().find(|s| s.id == id) {
            s.refcount = s.refcount.saturating_add(1);
        }
    }
    /// Scrubs a video backing (`channel::release_video_final`), frees any scatter chain, and releases OS
    /// resources once no live memory handle or export pin still references `(gpu, backing)`.
    ///
    /// A GPU's RUSD system buffer (`rusd::Table::is_buffer`) is skipped because only
    /// [`crate::rmapi::node`]'s `rusd_release` may free it.
    #[inline(never)]
    pub fn release_backing_if_unreferenced(
        &mut self,
        os: &mut dyn OsMemory,
        engine: &mut dyn Engine,
        gpu: u32,
        size: u64,
        backing: Backing,
    ) {
        if matches!(
            backing,
            Backing::Virtual { .. } | Backing::QuarantinedVirtual { .. } | Backing::Register { .. }
        ) {
            return;
        }
        if let Backing::System { pages, .. } = backing {
            if self.rusd.is_buffer(gpu, pages) {
                return;
            }
        }
        if !channel::release_video_if_unreferenced(&mut self.memory, engine, gpu, backing) {
            return;
        }
        let tmp = memory::Object {
            client: 0,
            handle: 0,
            gpu,
            size,
            backing,
            p2p: 0,
            device_read_only: false,
            duped: false,
        };
        memory::release(&tmp, os);
    }

    /// Drops one export pin for `(gpu, backing)` and releases the backing if no live memory
    /// handle or remaining export pin still references it.
    #[inline(never)]
    pub fn unpin_and_release_backing(
        &mut self,
        os: &mut dyn OsMemory,
        engine: &mut dyn Engine,
        gpu: u32,
        size: u64,
        backing: Backing,
    ) {
        self.memory.unpin_export(gpu, backing);
        self.release_backing_if_unreferenced(os, engine, gpu, size, backing);
    }

    pub fn release_semsurf_ref(&mut self, id: u32, os: &mut dyn OsMemory, engine: &mut dyn Engine) {
        if id == 0 {
            return;
        }
        let mut drop_id = None;
        for slot in self.semsurfs.iter_mut() {
            if let Some(s) = slot {
                if s.id == id {
                    s.refcount = s.refcount.saturating_sub(1);
                    if s.refcount == 0 {
                        drop_id = Some(id);
                        *slot = None;
                    }
                    break;
                }
            }
        }
        if let Some(id) = drop_id {
            for wslot in self.semsurf_waiters.iter_mut() {
                if wslot.is_some_and(|w| w.semsurf_id == id) {
                    *wslot = None;
                }
            }
            for pin_handle in [0x8000_0000 | id, 0x9000_0000 | id] {
                if let Some(mem) = self.memory.remove(0, pin_handle) {
                    self.release_backing_if_unreferenced(
                        os,
                        engine,
                        mem.gpu,
                        mem.size,
                        mem.backing,
                    );
                }
            }
        }
    }

    fn add_semsurf_waiter(&mut self, mut waiter: SemSurfWaiter) -> Option<usize> {
        waiter.order = next_semsurf_waiter_order();
        self.semsurf_waiters.insert(waiter)
    }

    pub fn register_semsurf_waiter(
        &mut self,
        rec: &SemSurfEntry,
        waiter: SemSurfWaiter,
        os: &mut dyn OsMemory,
    ) -> NvStatus {
        let Some(slot) = self.add_semsurf_waiter(waiter) else {
            return status::NO_MEMORY;
        };
        let st = self.update_semsurf_threshold(rec, waiter.index, os);
        if st == status::BUSY_RETRY {
            self.semsurf_waiters[slot]
                .as_mut()
                .unwrap()
                .threshold_pending = true;
        } else if st != status::OK {
            self.semsurf_waiters[slot] = None;
            return st;
        }
        status::OK
    }

    fn find_oldest_semsurf_waiter(
        &self,
        client: u32,
        semsurf_id: u32,
        index: u64,
        wait_val: u64,
        notify_handle: u64,
    ) -> Option<(u64, usize)> {
        let mut first: Option<(u64, usize)> = None;
        for (idx, slot) in self.semsurf_waiters.iter().enumerate() {
            if let Some(w) = slot {
                if w.client == client
                    && w.semsurf_id == semsurf_id
                    && w.index == index
                    && w.wait_val == wait_val
                    && w.notify_handle == notify_handle
                    && first.is_none_or(|(order, _)| w.order < order)
                {
                    first = Some((w.order, idx));
                }
            }
        }
        first
    }

    /// Returns the lowest registration `order` of a matching waiter, if any.
    pub fn oldest_semsurf_waiter_order(
        &self,
        client: u32,
        semsurf_id: u32,
        index: u64,
        wait_val: u64,
        notify_handle: u64,
    ) -> Option<u64> {
        self.find_oldest_semsurf_waiter(client, semsurf_id, index, wait_val, notify_handle)
            .map(|(order, _)| order)
    }

    /// Removes the waiter. Of several that match, the one registered first.
    pub fn remove_semsurf_waiter(
        &mut self,
        client: u32,
        semsurf_id: u32,
        index: u64,
        wait_val: u64,
        notify_handle: u64,
    ) -> bool {
        let first =
            self.find_oldest_semsurf_waiter(client, semsurf_id, index, wait_val, notify_handle);
        if let Some((_, idx)) = first {
            self.semsurf_waiters[idx] = None;
        }
        first.is_some()
    }

    pub fn has_semsurf_waiters(&self) -> bool {
        self.semsurf_waiters.iter().any(Option::is_some)
    }

    pub fn has_client_semsurf_handle(&self, client: u32, semsurf_id: u32) -> bool {
        if semsurf_id == 0 {
            return false;
        }
        self.entries.iter().flatten().any(|e| {
            e.client == client && e.kind == Kind::SemaphoreSurface && e.instance == semsurf_id
        })
    }

    #[inline(never)]
    pub fn remove_client_semsurf_waiters(
        &mut self,
        client: u32,
        semsurf_id: u32,
        os: &mut dyn OsMemory,
    ) {
        if semsurf_id == 0 {
            return;
        }
        let rec = self.find_semsurf(semsurf_id);
        let monitored = rec.is_some_and(|r| r.monitored_fence);
        loop {
            let mut dirty = [0u64; 16];
            let mut dirty_count = 0usize;
            let mut more = false;
            for wslot in self.semsurf_waiters.iter_mut() {
                let Some(w) = *wslot else {
                    continue;
                };
                if w.client != client || w.semsurf_id != semsurf_id {
                    continue;
                }
                if monitored && !dirty[..dirty_count].contains(&w.index) {
                    if dirty_count == dirty.len() {
                        more = true;
                        break;
                    }
                    dirty[dirty_count] = w.index;
                    dirty_count += 1;
                }
                *wslot = None;
                if w.callback_fn != 0 && w.handle != 0 {
                    os.cancel_kernel_event(w.gpu, w.client, w.handle);
                }
            }
            if let Some(rec) = rec {
                for &idx in &dirty[..dirty_count] {
                    self.update_semsurf_threshold(&rec, idx, os);
                }
            }
            if !more {
                break;
            }
        }
    }

    fn space_slot(&self, client: u32, handle: u32) -> Option<usize> {
        if handle == 0 || self.spaces_live == 0 {
            return None;
        }
        if self.space_index.is_active() {
            return self.space_index.find(client, handle, |slot| {
                self.spaces[slot]
                    .is_some_and(|entry| entry.client == client && entry.handle == handle)
            });
        }
        self.spaces.iter().position(|slot| {
            slot.is_some_and(|entry| entry.client == client && entry.handle == handle)
        })
    }

    fn find_space_entry(&self, client: u32, handle: u32) -> Option<SpaceEntry> {
        let slot = self.space_slot(client, handle)?;
        self.spaces[slot]
    }

    fn insert_space_entry(&mut self, entry: SpaceEntry) -> Result<(), NvStatus> {
        let slot = self
            .spaces
            .alloc_slot()
            .ok_or(status::INSUFFICIENT_RESOURCES)?;
        self.spaces[slot] = Some(entry);
        self.space_index.insert(entry.client, entry.handle, slot);
        self.spaces_live += 1;
        Ok(())
    }

    fn clear_space_slot(&mut self, slot: usize) -> Option<SpaceEntry> {
        let removed = self.spaces.clear_slot(slot)?;
        self.space_index
            .remove(removed.client, removed.handle, slot);
        self.spaces_live = self.spaces_live.saturating_sub(1);
        Some(removed)
    }

    fn flush_unstamped_virtual_roots(&mut self, fallback_client_device: Option<(u32, Entry)>) {
        if !self.memory.has_unstamped_virtuals() {
            return;
        }
        let Self {
            memory,
            spaces,
            space_index,
            spaces_live,
            entries,
            entry_index,
            device_by_client_index,
            devices_live,
            ..
        } = self;
        memory.drain_unstamped_virtual_roots(|c, h, g, s| {
            resolve_hw_root_in(
                spaces,
                space_index,
                *spaces_live,
                entries,
                entry_index,
                device_by_client_index,
                *devices_live,
                c,
                h,
                g,
                s,
                fallback_client_device,
            )
        });
    }

    fn refresh_virtual_roots_for_space(&mut self, gpu: u32, space_id: u64) {
        if space_id == 0 {
            return;
        }
        let Self {
            memory,
            spaces,
            space_index,
            spaces_live,
            entries,
            entry_index,
            device_by_client_index,
            devices_live,
            ..
        } = self;
        if gpu != 0 {
            memory.refresh_virtual_roots_for_space(gpu, space_id, |c, h, g, s| {
                resolve_hw_root_in(
                    spaces,
                    space_index,
                    *spaces_live,
                    entries,
                    entry_index,
                    device_by_client_index,
                    *devices_live,
                    c,
                    h,
                    g,
                    s,
                    None,
                )
            });
        } else {
            memory.refresh_virtual_roots_for_space_any_gpu(space_id, |c, h, g, s| {
                resolve_hw_root_in(
                    spaces,
                    space_index,
                    *spaces_live,
                    entries,
                    entry_index,
                    device_by_client_index,
                    *devices_live,
                    c,
                    h,
                    g,
                    s,
                    None,
                )
            });
        }
    }

    fn refresh_virtual_roots_for_client(&mut self, client: u32) {
        if client == 0 {
            return;
        }
        let Self {
            memory,
            spaces,
            space_index,
            spaces_live,
            entries,
            entry_index,
            device_by_client_index,
            devices_live,
            ..
        } = self;
        memory.refresh_virtual_roots_for_client(client, |c, h, g, s| {
            resolve_hw_root_in(
                spaces,
                space_index,
                *spaces_live,
                entries,
                entry_index,
                device_by_client_index,
                *devices_live,
                c,
                h,
                g,
                s,
                None,
            )
        });
    }

    /// Allocates a dynamic DMA VA range checking reservations across all handles sharing the
    /// same hardware root / `space_id` as well as all live and pending-cleanup `dma_maps` records
    /// on the same `(gpu, space_pdb, space_id)` root (aligning with [`Self::reserve_dma_map`]).
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    pub fn alloc_dma_va(
        &mut self,
        client: u32,
        space: u32,
        dma: u32,
        memory: u32,
        gpu: u32,
        space_pdb: u64,
        space_id: u64,
        size: u64,
        mapped_size: u64,
        shared_gpu: Option<(u32, u64)>,
    ) -> Option<(u64, usize)> {
        #[cfg(test)]
        {
            self.alloc_dma_va_calls += 1;
        }
        let space_entry = self.find_space_entry(client, space);
        let target_explicit_new =
            space_entry.is_some_and(|e| matches!(e.space, Constructed::New(_)));
        let target_space_id = if space_id != 0 {
            Some(space_id)
        } else if let Some(e) = space_entry {
            Some(e.space_id)
        } else {
            self.ancestor_device(client, dma)
                .and_then(|e| {
                    (e.gpu_id == gpu && e.default_space_id != 0).then_some(e.default_space_id)
                })
                .or_else(|| {
                    self.shared_device_with_default_space(client, gpu)
                        .map(|e| e.default_space_id)
                })
        };
        let t_sid = target_space_id.unwrap_or(0);
        let hw_space = if target_explicit_new && space_pdb == 0 {
            None
        } else {
            Some((gpu, space_pdb, t_sid))
        };
        self.flush_unstamped_virtual_roots(None);
        if shared_gpu.is_none()
            && target_space_id.is_some()
            && self.memory.can_use_virt_root_index()
        {
            let Self {
                memory: mem_table,
                dma_maps,
                dma_maps_live,
                dma_maps_by_sid,
                dma_maps_sid_live,
                dma_maps_by_pdb,
                dma_maps_pdb_live,
                dma_maps_by_dma,
                dma_maps_dma_live,
                dma_maps_nosid_pdb_live,
                ..
            } = self;
            return mem_table.alloc_dma_va_indexed(
                client,
                space,
                dma,
                memory,
                size,
                mapped_size,
                gpu,
                target_explicit_new,
                space_pdb,
                t_sid,
                |push| {
                    push_matching_dma_maps_in(
                        dma_maps,
                        *dma_maps_live,
                        dma_maps_by_sid,
                        *dma_maps_sid_live,
                        dma_maps_by_pdb,
                        *dma_maps_pdb_live,
                        dma_maps_by_dma,
                        *dma_maps_dma_live,
                        *dma_maps_nosid_pdb_live,
                        hw_space.is_some(),
                        gpu,
                        space_pdb,
                        t_sid,
                        Some((client, dma)),
                        push,
                    )
                },
            );
        }
        self.alloc_dma_va_fallback(
            client,
            space,
            dma,
            memory,
            gpu,
            target_explicit_new,
            space_pdb,
            target_space_id,
            t_sid,
            shared_gpu,
            hw_space,
            size,
            mapped_size,
        )
    }

    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    fn alloc_dma_va_fallback(
        &mut self,
        client: u32,
        space: u32,
        dma: u32,
        memory: u32,
        gpu: u32,
        target_explicit_new: bool,
        space_pdb: u64,
        target_space_id: Option<u64>,
        t_sid: u64,
        shared_gpu: Option<(u32, u64)>,
        hw_space: Option<(u32, u64, u64)>,
        size: u64,
        mapped_size: u64,
    ) -> Option<(u64, usize)> {
        let Self {
            memory: mem_table,
            spaces,
            space_index,
            spaces_live,
            entries,
            entry_index,
            device_by_client_index,
            devices_live,
            dma_maps,
            dma_maps_live,
            dma_maps_by_sid,
            dma_maps_sid_live,
            dma_maps_by_pdb,
            dma_maps_pdb_live,
            dma_maps_by_dma,
            dma_maps_dma_live,
            dma_maps_nosid_pdb_live,
            ..
        } = self;
        mem_table.alloc_dma_va_in_space_with_extra(
            client,
            space,
            dma,
            memory,
            size,
            mapped_size,
            shared_gpu,
            hw_space,
            |c, h, obj_gpu, s| {
                if c == 0 {
                    return false;
                }
                if target_space_id.is_none() && s == 0 {
                    return c == client && (obj_gpu == 0 || obj_gpu == gpu);
                }
                if let Some((o_gpu, o_explicit_new, o_pdb, o_sid)) = resolve_hw_root_in(
                    spaces,
                    space_index,
                    *spaces_live,
                    entries,
                    entry_index,
                    device_by_client_index,
                    *devices_live,
                    c,
                    h,
                    obj_gpu,
                    s,
                    None,
                ) {
                    hw_root_matches(
                        o_gpu,
                        o_explicit_new,
                        o_pdb,
                        o_sid,
                        gpu,
                        target_explicit_new,
                        space_pdb,
                        t_sid,
                    )
                } else {
                    false
                }
            },
            |push| {
                push_matching_dma_maps_in(
                    dma_maps,
                    *dma_maps_live,
                    dma_maps_by_sid,
                    *dma_maps_sid_live,
                    dma_maps_by_pdb,
                    *dma_maps_pdb_live,
                    dma_maps_by_dma,
                    *dma_maps_dma_live,
                    *dma_maps_nosid_pdb_live,
                    hw_space.is_some(),
                    gpu,
                    space_pdb,
                    t_sid,
                    Some((client, dma)),
                    push,
                )
            },
        )
    }

    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    fn virtual_alloc_indexed(
        &mut self,
        reply: &mut [u8],
        heap: &memory::Heap,
        gsp_reserved: Option<memory::Extent>,
        kernel_ctx_reserved: Option<memory::Extent>,
        turing_plus: bool,
        gpu_id: u32,
        target_explicit_new: bool,
        target_space_pdb: u64,
        target_space_id: u64,
        include_dma_maps: bool,
    ) -> Result<Option<memory::Extent>, NvStatus> {
        let Self {
            memory,
            dma_maps,
            dma_maps_live,
            dma_maps_by_sid,
            dma_maps_sid_live,
            dma_maps_by_pdb,
            dma_maps_pdb_live,
            dma_maps_by_dma,
            dma_maps_dma_live,
            dma_maps_nosid_pdb_live,
            ..
        } = self;
        memory.virtual_alloc_reserved_indexed(
            reply,
            heap,
            gsp_reserved,
            kernel_ctx_reserved,
            turing_plus,
            gpu_id,
            target_explicit_new,
            target_space_pdb,
            target_space_id,
            |push| {
                if !include_dma_maps {
                    return true;
                }
                push_matching_dma_maps_in(
                    dma_maps,
                    *dma_maps_live,
                    dma_maps_by_sid,
                    *dma_maps_sid_live,
                    dma_maps_by_pdb,
                    *dma_maps_pdb_live,
                    dma_maps_by_dma,
                    *dma_maps_dma_live,
                    *dma_maps_nosid_pdb_live,
                    true,
                    gpu_id,
                    target_space_pdb,
                    target_space_id,
                    None,
                    push,
                )
            },
        )
    }

    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    fn virtual_alloc_fallback(
        &mut self,
        client: u32,
        device: Entry,
        reply: &mut [u8],
        heap: &memory::Heap,
        gsp_reserved: Option<memory::Extent>,
        kernel_ctx_reserved: Option<memory::Extent>,
        turing_plus: bool,
        target_explicit_new: bool,
        target_space_pdb: u64,
        target_space_id: u64,
        target_hw_space: Option<(u32, u64, u64)>,
    ) -> Result<Option<memory::Extent>, NvStatus> {
        let Self {
            memory,
            spaces,
            space_index,
            spaces_live,
            entries,
            entry_index,
            device_by_client_index,
            devices_live,
            dma_maps,
            dma_maps_live,
            dma_maps_by_sid,
            dma_maps_sid_live,
            dma_maps_by_pdb,
            dma_maps_pdb_live,
            dma_maps_by_dma,
            dma_maps_dma_live,
            dma_maps_nosid_pdb_live,
            ..
        } = self;
        memory.virtual_alloc_reserved_matching_with_pending(
            reply,
            heap,
            gsp_reserved,
            kernel_ctx_reserved,
            turing_plus,
            target_hw_space,
            |obj_client, obj_handle, obj_gpu, owner| {
                if obj_client == 0 || (obj_gpu != 0 && obj_gpu != device.gpu_id) {
                    return false;
                }
                let Some((o_gpu, o_explicit_new, o_pdb, o_sid)) = resolve_hw_root_in(
                    spaces,
                    space_index,
                    *spaces_live,
                    entries,
                    entry_index,
                    device_by_client_index,
                    *devices_live,
                    obj_client,
                    obj_handle,
                    obj_gpu,
                    owner,
                    Some((client, device)),
                ) else {
                    return false;
                };
                hw_root_matches(
                    o_gpu,
                    o_explicit_new,
                    o_pdb,
                    o_sid,
                    device.gpu_id,
                    target_explicit_new,
                    target_space_pdb,
                    target_space_id,
                )
            },
            |push| {
                // Unbound explicit VA spaces (`target_explicit_new && target_space_pdb == 0`) do
                // not share the native default root (`space_pdb == 0`); skip native `dma_maps`
                // records so occupancy agrees with `hw_root_matches`.
                if target_hw_space.is_none() {
                    return true;
                }
                push_matching_dma_maps_in(
                    dma_maps,
                    *dma_maps_live,
                    dma_maps_by_sid,
                    *dma_maps_sid_live,
                    dma_maps_by_pdb,
                    *dma_maps_pdb_live,
                    dma_maps_by_dma,
                    *dma_maps_dma_live,
                    *dma_maps_nosid_pdb_live,
                    true,
                    device.gpu_id,
                    target_space_pdb,
                    target_space_id,
                    None,
                    push,
                )
            },
        )
    }

    /// Returns the number of `SEMSURF_STRIDE`-byte (32 B) slots in `rec`, matching
    /// `semsurfConstruct_IMPL` (`0x26a587` / `0x26a643`).
    pub fn semsurf_slot_count(&self, rec: &SemSurfEntry) -> Option<u64> {
        let sem_mem = self.memory.find(0, rec.sem_pin)?;
        let mut slots = sem_mem.size / SEMSURF_STRIDE;
        if !rec.is_64bit && !rec.same_as_sem && rec.max_pin != 0 {
            let max_mem = self.memory.find(0, rec.max_pin)?;
            slots = slots.min(max_mem.size / SEMSURF_STRIDE);
        }
        Some(slots)
    }

    /// Reads slot `index` of `rec` using the exact 580.178.04 `_semsurfGetValue` (`0x269700`)
    /// algorithm: 64-bit load in 64-bit mode (`is_64bit || no maxSubmitted`), or 32-bit semaphore
    /// combined with 64-bit `maxSubmitted` at `+0x18` in 32-bit mode. Preserves `BUSY_RETRY` on
    /// transient pending-DMA-unmap refusal and maps invalid backing/other read failures to
    /// `INVALID_STATE`.
    #[inline(never)]
    pub fn read_semsurf_value(
        &self,
        rec: &SemSurfEntry,
        index: u64,
        os: &mut dyn OsMemory,
    ) -> Result<u64, NvStatus> {
        Self::read_semsurf_value_in(&self.memory, rec, index, os)
    }

    #[inline(never)]
    fn read_semsurf_value_in(
        memory: &memory::Table<A>,
        rec: &SemSurfEntry,
        index: u64,
        os: &mut dyn OsMemory,
    ) -> Result<u64, NvStatus> {
        let map_read_err = |st: NvStatus| {
            if st == status::BUSY_RETRY {
                status::BUSY_RETRY
            } else {
                status::INVALID_STATE
            }
        };
        let off = index
            .checked_mul(SEMSURF_STRIDE)
            .ok_or(status::INVALID_STATE)?;
        let sem_mem = memory.find(0, rec.sem_pin).ok_or(status::INVALID_STATE)?;
        let memory::Backing::System {
            pages: sem_pages, ..
        } = sem_mem.backing
        else {
            return Err(status::INVALID_STATE);
        };
        if off
            .checked_add(SEMSURF_STRIDE)
            .is_none_or(|end| end > sem_mem.size)
        {
            return Err(status::INVALID_STATE);
        }
        if rec.is_64bit || (!rec.same_as_sem && rec.max_pin == 0) {
            return os
                .kernel_read_u64_status(sem_mem.gpu, sem_pages, off)
                .map_err(map_read_err);
        }
        let sem32 = u64::from(
            os.kernel_read_u32_status(sem_mem.gpu, sem_pages, off)
                .map_err(map_read_err)?,
        );
        let (max_gpu, max_pages) = if rec.same_as_sem {
            (sem_mem.gpu, sem_pages)
        } else {
            let max_mem = memory.find(0, rec.max_pin).ok_or(status::INVALID_STATE)?;
            let memory::Backing::System { pages, .. } = max_mem.backing else {
                return Err(status::INVALID_STATE);
            };
            if off
                .checked_add(SEMSURF_STRIDE)
                .is_none_or(|end| end > max_mem.size)
            {
                return Err(status::INVALID_STATE);
            }
            (max_mem.gpu, pages)
        };
        let mut max_sub = os
            .kernel_read_u64_status(max_gpu, max_pages, off + SEMSURF_MAX_SUBMITTED_OFF)
            .map_err(map_read_err)?;
        if (max_sub & 0xffff_ffff) < sem32 {
            max_sub = max_sub.wrapping_sub(0x1_0000_0000);
        }
        Ok((max_sub & 0xffff_ffff_0000_0000) | sem32)
    }

    /// Writes `val` to slot `index` of `rec` using the exact 580.178.04 `_semsurfSetValue`
    /// (`0x2697e0`) algorithm: 64-bit store in 64-bit mode, or updating `maxSubmitted` at `+0x18`
    /// (`if val > max_sub`) before writing the 32-bit payload at `+0x00` in 32-bit mode.
    /// Preserves `BUSY_RETRY` on transient pending-DMA-unmap refusal and maps invalid backing or
    /// permanent I/O errors to `INVALID_STATE`.
    #[inline(never)]
    pub fn write_semsurf_value(
        &self,
        rec: &SemSurfEntry,
        index: u64,
        val: u64,
        os: &mut dyn OsMemory,
    ) -> Result<(), NvStatus> {
        Self::write_semsurf_value_in(&self.memory, rec, index, val, os)
    }

    #[inline(never)]
    fn write_semsurf_value_in(
        memory: &memory::Table<A>,
        rec: &SemSurfEntry,
        index: u64,
        val: u64,
        os: &mut dyn OsMemory,
    ) -> Result<(), NvStatus> {
        let map_err = |st: NvStatus| {
            if st == status::BUSY_RETRY {
                status::BUSY_RETRY
            } else {
                status::INVALID_STATE
            }
        };
        let off = index
            .checked_mul(SEMSURF_STRIDE)
            .ok_or(status::INVALID_STATE)?;
        let sem_mem = memory.find(0, rec.sem_pin).ok_or(status::INVALID_STATE)?;
        let memory::Backing::System {
            pages: sem_pages, ..
        } = sem_mem.backing
        else {
            return Err(status::INVALID_STATE);
        };
        if off
            .checked_add(SEMSURF_STRIDE)
            .is_none_or(|end| end > sem_mem.size)
        {
            return Err(status::INVALID_STATE);
        }
        if rec.is_64bit || (!rec.same_as_sem && rec.max_pin == 0) {
            let st = os.kernel_write(sem_mem.gpu, sem_pages, off, &val.to_le_bytes());
            return if st == status::OK {
                Ok(())
            } else {
                Err(map_err(st))
            };
        }
        let (max_gpu, max_pages) = if rec.same_as_sem {
            (sem_mem.gpu, sem_pages)
        } else {
            let max_mem = memory.find(0, rec.max_pin).ok_or(status::INVALID_STATE)?;
            let memory::Backing::System { pages, .. } = max_mem.backing else {
                return Err(status::INVALID_STATE);
            };
            if off
                .checked_add(SEMSURF_STRIDE)
                .is_none_or(|end| end > max_mem.size)
            {
                return Err(status::INVALID_STATE);
            }
            (max_mem.gpu, pages)
        };
        let max_sub = os
            .kernel_read_u64_status(max_gpu, max_pages, off + SEMSURF_MAX_SUBMITTED_OFF)
            .map_err(map_err)?;
        let updated_max = val > max_sub;
        if updated_max {
            let st = os.kernel_write(
                max_gpu,
                max_pages,
                off + SEMSURF_MAX_SUBMITTED_OFF,
                &val.to_le_bytes(),
            );
            if st != status::OK {
                return Err(map_err(st));
            }
        }
        let st = os.kernel_write(sem_mem.gpu, sem_pages, off, &(val as u32).to_le_bytes());
        if st != status::OK {
            if updated_max {
                let _ = os.kernel_write(
                    max_gpu,
                    max_pages,
                    off + SEMSURF_MAX_SUBMITTED_OFF,
                    &max_sub.to_le_bytes(),
                );
            }
            return Err(map_err(st));
        }
        Ok(())
    }

    fn semsurf_threshold_backing(
        mem: &memory::Table<A>,
        rec: &SemSurfEntry,
        index: u64,
    ) -> Option<(u32, memory::OsToken, u64)> {
        let off = index
            .checked_mul(SEMSURF_STRIDE)?
            .checked_add(SEMSURF_MONITORED_FENCE_OFF)?;
        let sem_mem = mem.find(0, rec.sem_pin)?;
        let memory::Backing::System { pages, .. } = sem_mem.backing else {
            return None;
        };
        if off.checked_add(8)? > sem_mem.size {
            return None;
        }
        Some((sem_mem.gpu, pages, off))
    }

    /// Updates `monitoredFenceThreshold` to the minimum pending wait for the slot.
    #[inline(never)]
    pub fn update_semsurf_threshold(
        &self,
        rec: &SemSurfEntry,
        index: u64,
        os: &mut dyn OsMemory,
    ) -> NvStatus {
        if !rec.monitored_fence {
            return status::OK;
        }
        let Some((gpu, pages, off)) = Self::semsurf_threshold_backing(&self.memory, rec, index)
        else {
            return status::INVALID_STATE;
        };
        let min_wait = self
            .semsurf_waiters
            .iter()
            .flatten()
            .filter(|w| w.semsurf_id == rec.id && w.index == index)
            .map(|w| w.wait_val)
            .min()
            .unwrap_or(u64::MAX);
        os.kernel_write(gpu, pages, off, &min_wait.to_le_bytes())
    }

    /// Arms the non-stall interrupt for a monitored-fence wait on Ampere+.
    #[inline(never)]
    pub fn lower_semsurf_threshold(
        &self,
        rec: &SemSurfEntry,
        index: u64,
        wait_val: u64,
        os: &mut dyn OsMemory,
    ) -> NvStatus {
        Self::lower_semsurf_threshold_in(&self.memory, rec, index, wait_val, os)
    }

    fn lower_semsurf_threshold_in(
        mem: &memory::Table<A>,
        rec: &SemSurfEntry,
        index: u64,
        wait_val: u64,
        os: &mut dyn OsMemory,
    ) -> NvStatus {
        if !rec.monitored_fence {
            return status::OK;
        }
        let Some((gpu, pages, off)) = Self::semsurf_threshold_backing(mem, rec, index) else {
            return status::INVALID_STATE;
        };
        match os.kernel_read_u64_status(gpu, pages, off) {
            Ok(cur) if wait_val < cur => os.kernel_write(gpu, pages, off, &wait_val.to_le_bytes()),
            Ok(_) => status::OK,
            Err(st) => st,
        }
    }

    /// Evaluates active `0x00da` semaphore surface waiters against their backing system memory
    /// slots, matching 580.178.04 `_semsurfEventCallback` + `_semsurfNotifyCompleted`.
    /// For each waiter with `cur >= wait_val`: removes the waiter, writes `new_val` when
    /// non-zero (`> cur`), updates monitored-fence threshold, and appends its notification target
    /// to `out`. Repeats up to 4 passes when a `new_val` write may satisfy chained waiters on the
    /// same slot. Waiters that hit transient `BUSY_RETRY` on read/write remain pending for a
    /// subsequent retry pass.
    #[inline(never)]
    pub fn poll_semsurf_waiters(
        &mut self,
        gpu_filter: Option<u32>,
        os: &mut dyn OsMemory,
        out: &mut [FiredSemWaiter],
    ) -> usize {
        let mut emitted = 0usize;
        let mut chain_passes = 0u32;
        loop {
            let mut wrote_new = false;
            let mut dirty_overflow = false;
            let mut dirty_slots = [(0u32, 0u64); 16];
            let mut dirty_count = 0usize;
            for slot in self.semsurf_waiters.iter_mut() {
                if emitted >= out.len() {
                    break;
                }
                let Some(w) = *slot else {
                    continue;
                };
                if gpu_filter.is_some_and(|g| g != w.gpu) {
                    continue;
                }
                let Some(rec) = self
                    .semsurfs
                    .iter()
                    .flatten()
                    .find(|s| s.id == w.semsurf_id)
                    .copied()
                else {
                    *slot = None;
                    continue;
                };
                let Ok(cur) = Self::read_semsurf_value_in(&self.memory, &rec, w.index, os) else {
                    continue;
                };
                if cur < w.wait_val {
                    if w.threshold_pending
                        && Self::lower_semsurf_threshold_in(
                            &self.memory,
                            &rec,
                            w.index,
                            w.wait_val,
                            os,
                        ) == status::OK
                    {
                        slot.as_mut().unwrap().threshold_pending = false;
                    }
                    continue;
                }
                let key = (rec.id, w.index);
                let need_dirty = rec.monitored_fence && !dirty_slots[..dirty_count].contains(&key);
                if need_dirty && dirty_count == dirty_slots.len() {
                    dirty_overflow = true;
                    break;
                }
                if w.new_val != 0 && w.new_val > cur {
                    if Self::write_semsurf_value_in(&self.memory, &rec, w.index, w.new_val, os)
                        .is_err()
                    {
                        continue;
                    }
                    wrote_new = true;
                }
                *slot = None;
                if need_dirty {
                    dirty_slots[dirty_count] = key;
                    dirty_count += 1;
                }
                let os_file = if w.os_record != 0 {
                    self.events
                        .os
                        .iter()
                        .flatten()
                        .find(|o| o.serial == w.os_record)
                        .map_or(0, |o| o.file)
                } else {
                    0
                };
                if w.callback_fn != 0 || os_file != 0 {
                    out[emitted] = FiredSemWaiter {
                        gpu: w.gpu,
                        client: w.client,
                        handle: w.handle,
                        callback_fn: w.callback_fn,
                        callback_arg: w.callback_arg,
                        os_file,
                    };
                    emitted += 1;
                }
            }
            for &(sid, idx) in &dirty_slots[..dirty_count] {
                if let Some(rec) = self.find_semsurf(sid) {
                    self.update_semsurf_threshold(&rec, idx, os);
                }
            }
            if emitted >= out.len() {
                break;
            }
            if dirty_overflow {
                continue;
            }
            chain_passes += 1;
            if !wrote_new || chain_passes >= 4 {
                break;
            }
        }
        emitted
    }
    fn entry_slot(&self, client: u32, handle: u32) -> Option<usize> {
        if self.entry_index.is_active() {
            return self.entry_index.find(client, handle, |slot| {
                self.entries[slot]
                    .is_some_and(|entry| entry.client == client && entry.handle == handle)
            });
        }
        self.entries.iter().position(|slot| {
            slot.is_some_and(|entry| entry.client == client && entry.handle == handle)
        })
    }
    pub fn find(&self, client: u32, handle: u32) -> Option<Entry> {
        let slot = self.entry_slot(client, handle)?;
        self.entries[slot]
    }
    fn find_device(&self, client: u32, handle: u32) -> Option<Entry> {
        if handle == 0 {
            return None;
        }
        if self.entry_index.is_active() {
            let slot =
                lowest_indexed_slot_where(&self.entries, &self.entry_index, client, handle, |e| {
                    e.kind == Kind::Device
                })?;
            return self.entries[slot];
        }
        self.entries
            .iter()
            .flatten()
            .find(|e| e.client == client && e.handle == handle && e.kind == Kind::Device)
            .copied()
    }
    pub fn entries(&self) -> impl Iterator<Item = &Entry> {
        self.entries.iter().flatten()
    }
    /// Resolves a `Kind::ContextDma` handle to its underlying `hMemory` handle and byte offset,
    /// returning `(handle, 0)` unchanged for all other handles.
    pub fn resolve_memory_with_offset(&self, client: u32, handle: u32) -> (u32, u64) {
        match self.find(client, handle) {
            Some(entry) if entry.kind == Kind::ContextDma && entry.instance != 0 => {
                let off = if entry.ctxdma_offset != 0 {
                    entry.ctxdma_offset
                } else {
                    entry.dma_offset
                };
                (entry.instance, off)
            }
            _ => (handle, 0),
        }
    }
    /// Resolves a `Kind::ContextDma` handle to its underlying `hMemory` handle,
    /// returning `handle` unchanged for all other handles.
    pub fn resolve_memory_handle(&self, client: u32, handle: u32) -> u32 {
        self.resolve_memory_with_offset(client, handle).0
    }
    /// Returns the first `Subdevice` handle belonging to `(client, gpu_id)`,
    /// matching `Some(gpu_id)` exactly (including `0`) or any GPU when `None`.
    pub fn first_subdevice_for_gpu(&self, client: u32, gpu_id: Option<u32>) -> Option<u32> {
        self.entries
            .iter()
            .flatten()
            .find(|e| {
                e.client == client
                    && e.kind == Kind::Subdevice
                    && gpu_id.is_none_or(|id| e.gpu_id == id)
            })
            .map(|e| e.handle)
    }
    fn mem_mapper_context_dma(&self, client: u32, handle: u32) -> Option<(u32, u64)> {
        let slot = self.entry_slot(client, handle)?;
        let entry = self.entries[slot].as_ref()?;
        (entry.kind == Kind::ContextDma && entry.instance != 0)
            .then(|| (entry.instance, self.entry_ids.get(slot)))
    }

    /// Returns the monotonic instance identity of a live `Kind::ContextDma` entry.
    pub fn context_dma_object_id(&self, client: u32, handle: u32) -> Option<u64> {
        let slot = self.entry_slot(client, handle)?;
        let entry = self.entries[slot].as_ref()?;
        (entry.kind == Kind::ContextDma).then(|| self.entry_ids.get(slot))
    }

    fn mem_mapper_semsurf_id(&self, client: u32, handle: u32) -> Option<u64> {
        let slot = self.entry_slot(client, handle)?;
        let entry = self.entries[slot].as_ref()?;
        (entry.kind == Kind::SemaphoreSurface && self.find_semsurf(entry.instance).is_some())
            .then(|| self.entry_ids.get(slot))
    }

    /// Captures the identities of the handles referenced by a Memory Mapper operation.
    pub fn stamp_mem_mapper_op(&self, client: u32, h_semsurf: u32, op: &mut MemMapperNode) {
        op.virt_obj_id = 0;
        op.phys_obj_id = 0;
        op.ctxdma_obj_id = 0;
        op.semsurf_obj_id = 0;
        if matches!(op.op_type, 1 | 2) {
            op.virt_obj_id = self
                .memory
                .object_id(client, op.h_virt)
                .unwrap_or(MM_OBJ_ID_MISSING);
        }
        if op.op_type == 1 {
            let (h_phys, ctxdma_id) = self
                .mem_mapper_context_dma(client, op.h_phys)
                .unwrap_or((op.h_phys, 0));
            op.phys_obj_id = self
                .memory
                .object_id(client, h_phys)
                .unwrap_or(MM_OBJ_ID_MISSING);
            op.ctxdma_obj_id = ctxdma_id;
        }
        if matches!(op.op_type, 3 | 4) {
            op.semsurf_obj_id = self
                .mem_mapper_semsurf_id(client, h_semsurf)
                .unwrap_or(MM_OBJ_ID_MISSING);
        }
    }

    /// Rejects a queued operation whose handles were freed or reused since submission.
    pub fn verify_mem_mapper_op(
        &self,
        client: u32,
        h_semsurf: u32,
        op: &MemMapperNode,
    ) -> Result<(), NvStatus> {
        let virt_id = if matches!(op.op_type, 1 | 2) {
            self.memory.object_id(client, op.h_virt)
        } else {
            None
        };
        let (phys_id, ctxdma_id) = if op.op_type == 1 {
            let (h_phys, ctxdma_id) = self
                .mem_mapper_context_dma(client, op.h_phys)
                .unwrap_or((op.h_phys, 0));
            (
                self.memory.object_id(client, h_phys),
                (ctxdma_id != 0).then_some(ctxdma_id),
            )
        } else {
            (None, None)
        };
        let semsurf_id = if matches!(op.op_type, 3 | 4) {
            self.mem_mapper_semsurf_id(client, h_semsurf)
        } else {
            None
        };
        super::mem_mapper::verify_mm_op_identities(op, virt_id, phys_id, ctxdma_id, semsurf_id)
            .map_err(NvStatus)
    }

    pub fn insert_entry(&mut self, entry: Entry) -> Result<(), NvStatus> {
        let slot = self
            .entries
            .alloc_slot()
            .ok_or(status::INSUFFICIENT_RESOURCES)?;
        self.entry_ids.assign(slot)?;
        self.entries[slot] = Some(entry);
        self.entry_index.insert(entry.client, entry.handle, slot);
        if entry.kind == Kind::Device {
            self.device_by_client_index.insert(entry.client, 0, slot);
            self.devices_live += 1;
            if self.memory.has_zero_sid_virtuals() {
                self.refresh_virtual_roots_for_client(entry.client);
            }
        }
        Ok(())
    }
    /// The first device bound to `gpu_id`, in table order.
    pub fn device_on(&self, gpu_id: u32) -> Option<Entry> {
        self.device_on_matching(gpu_id, |_| true)
    }
    /// The first device bound to `gpu_id` whose client matches `pred`, in table order.
    pub fn device_on_matching(
        &self,
        gpu_id: u32,
        mut pred: impl FnMut(u32) -> bool,
    ) -> Option<Entry> {
        self.entries
            .iter()
            .flatten()
            .find(|entry| {
                entry.kind == Kind::Device && entry.gpu_id == gpu_id && pred(entry.client)
            })
            .copied()
    }
    /// Whether a device bound to `gpu_id` belongs to a client `counts` accepts.
    pub fn any_device_on(&self, gpu_id: u32, mut counts: impl FnMut(u32) -> bool) -> bool {
        self.entries.iter().flatten().any(|entry| {
            entry.kind == Kind::Device && entry.gpu_id == gpu_id && counts(entry.client)
        })
    }
    pub fn len(&self) -> usize {
        self.entries.iter().flatten().count()
    }
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
    fn insert(&mut self, entry: Entry) -> NvStatus {
        #[cfg(test)]
        if self.fail_entry_insert {
            return status::INSUFFICIENT_RESOURCES;
        }
        self.insert_entry(entry)
            .map_or_else(|st| st, |()| status::OK)
    }
    fn find_mut(&mut self, client: u32, handle: u32) -> Option<&mut Entry> {
        let slot = self.entry_slot(client, handle)?;
        self.entries[slot].as_mut()
    }
    /// The control cache's GPU attribute of an object.
    pub fn cache_instance(&self, client: u32, handle: u32) -> Option<u8> {
        self.find(client, handle)?.cache_instance
    }
    /// The address space behind a 0x90f1 object.
    pub fn space(&self, client: u32, handle: u32) -> Option<VaSpace> {
        self.find_space_entry(client, handle)
            .map(|entry| match entry.space {
                Constructed::New(space) | Constructed::DeviceDefault(space) => space,
            })
    }
    /// Whether the entries slab can accept another object entry.
    pub fn has_entry_room(&self) -> bool {
        self.entries.has_room()
    }
    /// Whether the VA-space slab can accept another `SpaceEntry`.
    pub fn has_space_room(&self) -> bool {
        self.spaces.has_room()
    }
    /// Whether the RUSD poll slab can accept another `UserSharedDataPoll` entry.
    pub fn has_user_shared_data_poll_room(&self) -> bool {
        self.user_shared_data_polls.has_room()
    }
    /// Whether `client` holds a live `AMPERE_SMC_CONFIG_SESSION` (`0xc639`) object
    /// (`_rmclientIsCapable(..., NV_RM_CAP_SYS_SMC_CONFIG)`, `client.c:857-891`).
    pub fn client_has_smc_config(&self, client: u32) -> bool {
        self.cap_sessions
            .iter()
            .flatten()
            .any(|s| s.client == client && s.class == CLASS_AMPERE_SMC_CONFIG_SESSION)
    }
    /// Whether `client` holds a live `AMPERE_SMC_MONITOR_SESSION` (`0xc640`) object
    /// (`_rmclientIsCapable(..., NV_RM_CAP_SYS_SMC_MONITOR)`, `client.c:872-891`).
    pub fn client_has_smc_monitor(&self, client: u32) -> bool {
        self.cap_sessions
            .iter()
            .flatten()
            .any(|s| s.client == client && s.class == CLASS_AMPERE_SMC_MONITOR_SESSION)
    }
    fn remove_cap_session(&mut self, client: u32, handle: u32) -> Option<u64> {
        for slot in self.cap_sessions.iter_mut() {
            if let Some(session) = *slot {
                if session.client == client && session.handle == handle {
                    *slot = None;
                    return Some(session.token);
                }
            }
        }
        None
    }
    /// Looks up the registered `(gpu_id, polled_data_mask)` for a `CLASS_USER_SHARED_DATA` handle.
    pub fn find_user_shared_data_poll(&self, client: u32, handle: u32) -> Option<(u32, u64)> {
        if self.user_shared_data_polls_live == 0 {
            return None;
        }
        self.user_shared_data_polls
            .iter()
            .flatten()
            .find(|e| e.client == client && e.handle == handle)
            .map(|e| (e.gpu_id, e.polled_data_mask))
    }
    /// Registers a `UserSharedDataPoll` entry for a duplicated `CLASS_USER_SHARED_DATA` handle.
    pub fn insert_user_shared_data_poll(
        &mut self,
        client: u32,
        handle: u32,
        gpu_id: u32,
        polled_data_mask: u64,
    ) -> Result<(), NvStatus> {
        let Some(slot) = self.user_shared_data_polls.ensure_slot() else {
            return Err(status::INSUFFICIENT_RESOURCES);
        };
        *slot = Some(UserSharedDataPoll {
            client,
            handle,
            gpu_id,
            polled_data_mask,
        });
        self.user_shared_data_polls_live += 1;
        Ok(())
    }
    /// Whether `(client, handle)` is a channel object (native Volta `Kind::Channel` or
    /// GSP-RM GPFIFO placeholder `Kind::BinaryApi` with a GPFIFO class).
    pub fn is_channel(&self, client: u32, handle: u32) -> bool {
        self.find(client, handle).is_some_and(|e| {
            e.kind == Kind::Channel
                || (e.kind == Kind::BinaryApi
                    && matches!(
                        e.instance,
                        0xc36f | 0xc46f | 0xc56f | 0xc76f | 0xc86f | 0xc96f | 0xca6f | 0xcb6f
                    ))
        })
    }
    /// Inserts a lightweight `Kind::BinaryApi` mirror entry for an object already
    /// allocated in GSP-RM (channel group, context share, or GPFIFO channel).
    pub fn insert_gsp_placeholder(
        &mut self,
        client: u32,
        handle: u32,
        parent: u32,
        class: u32,
    ) -> NvStatus {
        let gpu_id = self.find(client, parent).map_or(0, |p| p.gpu_id);
        self.insert(Entry {
            client,
            handle,
            parent,
            kind: Kind::BinaryApi,
            gpu_id,
            instance: class,
            cache_instance: None,
            watchdog: Requests::default(),
            resource_locks: [0; 3],
            va_mode: 0,
            va_plain: false,
            default_va_geometry: false,
            dma_offset: 0,
            dma_limit: 0,
            default_pdb: None,
            default_space_id: 0,
            ctxdma_flags: 0,
            ctxdma_offset: 0,
            ctxdma_limit: 0,
            is_notifier: false,
        })
    }
    /// Duplicates a 0x90f1 `SpaceEntry` from `(src_client, src_handle)` into
    /// `(dst_client, dst_handle)` so `NV_ESC_RM_DUP_OBJECT` preserves VA space metadata.
    pub fn dup_space(
        &mut self,
        src_client: u32,
        src_handle: u32,
        dst_client: u32,
        dst_handle: u32,
    ) -> NvStatus {
        let Some(src) = self.find_space_entry(src_client, src_handle) else {
            return status::OK;
        };
        match self.insert_space_entry(SpaceEntry {
            client: dst_client,
            handle: dst_handle,
            space_id: src.space_id,
            space: src.space,
            directory: src.directory,
        }) {
            Ok(()) => status::OK,
            Err(st) => st,
        }
    }
    /// Removes a `SpaceEntry` for `(client, handle)` (used on `NV_ESC_RM_DUP_OBJECT` rollback).
    pub fn remove_space(&mut self, client: u32, handle: u32) {
        let gpu = self
            .find(client, handle)
            .map(|e| e.gpu_id)
            .or_else(|| self.ancestor_device(client, handle).map(|d| d.gpu_id))
            .unwrap_or(0);
        let mut removed_sid = 0u64;
        while let Some(slot) = self.space_slot(client, handle) {
            if let Some(old) = self.clear_space_slot(slot) {
                removed_sid = old.space_id;
            }
        }
        if removed_sid != 0 {
            self.refresh_virtual_roots_for_space(gpu, removed_sid);
        }
    }
    /// Returns the page directory recorded for `(client, handle)`, if any.
    pub fn space_directory(&self, client: u32, handle: u32) -> Option<PageDir> {
        self.find_space_entry(client, handle)
            .and_then(|entry| entry.directory)
    }
    /// Resolves the SplitVAS/default page directory and owning GPU for `(client, va_space_handle)`,
    /// preserving `PageDir::sysmem` so callers never pass a sysmem root to VRAM walkers.
    ///
    /// Returns `Err(status::OBJECT_NOT_FOUND)` if `va_space_handle != 0` names an explicit VA space
    /// (not `Constructed::DeviceDefault`) with no recorded page directory, so callers never fall
    /// back to the device default space (`space_pdb == 0`) for an explicit VA space.
    pub fn resolve_space_page_dir_checked_with_gpu(
        &self,
        client: u32,
        va_space_handle: u32,
        device_handle: u32,
        virt_or_dma_handle: u32,
    ) -> Result<Option<(u32, PageDir)>, NvStatus> {
        let device_default = self
            .find_device(client, device_handle)
            .or_else(|| self.ancestor_device(client, virt_or_dma_handle))
            .or_else(|| self.ancestor_device(client, va_space_handle));
        if va_space_handle != 0 {
            if let Some(dir) = self.space_directory(client, va_space_handle) {
                let dir_gpu = self
                    .find(client, va_space_handle)
                    .map(|e| e.gpu_id)
                    .or_else(|| {
                        self.ancestor_device(client, va_space_handle)
                            .map(|d| d.gpu_id)
                    })
                    .unwrap_or(0);
                return Ok(Some((dir_gpu, dir)));
            }
            let space_entry = self.find_space_entry(client, va_space_handle);
            match space_entry.map(|entry| (entry.space_id, entry.space)) {
                Some((space_id, Constructed::DeviceDefault(_))) => {
                    let alias_dev = self.ancestor_device(client, va_space_handle);
                    if let Some(caller_dev) = device_default {
                        if space_id != caller_dev.default_space_id
                            || alias_dev.is_some_and(|a| a.gpu_id != caller_dev.gpu_id)
                        {
                            return Err(status::INVALID_ARGUMENT);
                        }
                    } else if alias_dev.is_some() {
                        return Err(status::INVALID_ARGUMENT);
                    }
                }
                Some((_, Constructed::New(_))) => {
                    return Err(status::OBJECT_NOT_FOUND);
                }
                None => return Err(status::OBJECT_NOT_FOUND),
            }
        } else if device_handle != 0 && virt_or_dma_handle != 0 {
            if let (Some(caller_dev), Some(virt_dev)) = (
                device_default,
                self.ancestor_device(client, virt_or_dma_handle),
            ) {
                if virt_dev.gpu_id != caller_dev.gpu_id
                    || virt_dev.default_space_id != caller_dev.default_space_id
                {
                    return Err(status::INVALID_ARGUMENT);
                }
            }
        }
        Ok(device_default.and_then(|d| d.default_pdb.map(|pdb| (d.gpu_id, pdb))))
    }
    /// Resolves the SplitVAS/default page directory and owning GPU for `(client, va_space_handle)`,
    /// preserving `PageDir::sysmem` so callers never pass a sysmem root to VRAM walkers.
    pub fn resolve_space_page_dir_with_gpu(
        &self,
        client: u32,
        va_space_handle: u32,
        device_handle: u32,
        virt_or_dma_handle: u32,
    ) -> Option<(u32, PageDir)> {
        self.resolve_space_page_dir_checked_with_gpu(
            client,
            va_space_handle,
            device_handle,
            virt_or_dma_handle,
        )
        .ok()
        .flatten()
    }
    /// Resolves the SplitVAS/default page directory for `(client, va_space_handle)`,
    /// preserving `PageDir::sysmem` so callers never pass a sysmem root to VRAM walkers.
    pub fn resolve_space_page_dir(
        &self,
        client: u32,
        va_space_handle: u32,
        device_handle: u32,
        virt_or_dma_handle: u32,
    ) -> Option<PageDir> {
        self.resolve_space_page_dir_with_gpu(
            client,
            va_space_handle,
            device_handle,
            virt_or_dma_handle,
        )
        .map(|(_, dir)| dir)
    }

    /// Resolves the SplitVAS/default page directory physical address for `(client, va_space_handle)`.
    pub fn resolve_space_pdb(
        &self,
        client: u32,
        va_space_handle: u32,
        device_handle: u32,
        virt_or_dma_handle: u32,
    ) -> u64 {
        self.resolve_space_page_dir(client, va_space_handle, device_handle, virt_or_dma_handle)
            .map_or(0, |d| d.address)
    }
    /// Returns the monotonic VA-space identity (`SpaceEntry::space_id`) for `(client, handle)`,
    /// or `0` if no such `0x90f1` space exists.
    pub fn space_id_of(&self, client: u32, handle: u32) -> u64 {
        self.find_space_entry(client, handle)
            .map_or(0, |e| e.space_id)
    }

    pub fn space_handle_with(
        &self,
        space_id: u64,
        mut matches: impl FnMut(u32, u32) -> bool,
    ) -> Option<(u32, u32)> {
        self.spaces
            .iter()
            .flatten()
            .find(|entry| entry.space_id == space_id && matches(entry.client, entry.handle))
            .map(|entry| (entry.client, entry.handle))
    }

    /// Returns the monotonic default VA-space identity (`Entry::default_space_id`) for Device
    /// `(client, device)`, or `0` if not found.
    pub fn device_default_space_id(&self, client: u32, device: u32) -> u64 {
        self.find_device(client, device)
            .map_or(0, |e| e.default_space_id)
    }

    /// Resolves the monotonic VA-space identity (`space_id`) for `(client, va_space_handle, device_handle, virt_or_dma_handle)`.
    pub fn resolve_space_id(
        &self,
        client: u32,
        va_space_handle: u32,
        device_handle: u32,
        virt_or_dma_handle: u32,
    ) -> u64 {
        if va_space_handle != 0 {
            let sid = self.space_id_of(client, va_space_handle);
            if sid != 0 {
                return sid;
            }
        }
        self.find_device(client, device_handle)
            .or_else(|| self.ancestor_device(client, virt_or_dma_handle))
            .or_else(|| self.ancestor_device(client, va_space_handle))
            .map_or(0, |d| d.default_space_id)
    }

    fn dma_map_account_add(&mut self, idx: usize, rec: &DmaMapRecord) {
        self.dma_maps_live += 1;
        if rec.space_id != 0 {
            let (k0, k1) = memory::space_sid_key(rec.gpu, rec.space_id);
            self.dma_maps_by_sid.insert(k0, k1, idx);
            self.dma_maps_sid_live += 1;
        }
        let (pk0, pk1) = memory::space_pdb_key(rec.gpu, rec.space_pdb);
        self.dma_maps_by_pdb.insert(pk0, pk1, idx);
        self.dma_maps_pdb_live += 1;
        if rec.space_pdb != 0 && rec.space_id == 0 {
            self.dma_maps_nosid_pdb_live += 1;
        }
        self.dma_maps_by_dma.insert(rec.client, rec.dma, idx);
        self.dma_maps_dma_live += 1;
        if rec.pending_cleanup {
            self.dma_maps_pending += 1;
            return;
        }
        if rec.client == 0 {
            return;
        }
        if !self.dma_map_refs_ensure() {
            return;
        }
        for h in [rec.dma, rec.memory, rec.resolved_mem] {
            if h != 0 {
                let b = Self::dma_map_ref_bucket(rec.client, h);
                match self.dma_map_ref_buckets[b].checked_add(1) {
                    Some(next) => self.dma_map_ref_buckets[b] = next,
                    None => {
                        self.dma_map_refs_disabled = true;
                        return;
                    }
                }
            }
        }
    }

    fn dma_map_account_remove(&mut self, idx: usize, rec: &DmaMapRecord) {
        self.dma_maps_live = self.dma_maps_live.saturating_sub(1);
        if rec.space_id != 0 {
            let (k0, k1) = memory::space_sid_key(rec.gpu, rec.space_id);
            self.dma_maps_by_sid.remove(k0, k1, idx);
            self.dma_maps_sid_live = self.dma_maps_sid_live.saturating_sub(1);
        }
        let (pk0, pk1) = memory::space_pdb_key(rec.gpu, rec.space_pdb);
        self.dma_maps_by_pdb.remove(pk0, pk1, idx);
        self.dma_maps_pdb_live = self.dma_maps_pdb_live.saturating_sub(1);
        if rec.space_pdb != 0 && rec.space_id == 0 {
            self.dma_maps_nosid_pdb_live = self.dma_maps_nosid_pdb_live.saturating_sub(1);
        }
        self.dma_maps_by_dma.remove(rec.client, rec.dma, idx);
        self.dma_maps_dma_live = self.dma_maps_dma_live.saturating_sub(1);
        if rec.pending_cleanup {
            self.dma_maps_pending = self.dma_maps_pending.saturating_sub(1);
            return;
        }
        if rec.client == 0
            || self.dma_map_refs_disabled
            || self.dma_map_ref_buckets.len() != DMA_MAP_REF_BUCKETS
        {
            return;
        }
        for h in [rec.dma, rec.memory, rec.resolved_mem] {
            if h != 0 {
                let b = Self::dma_map_ref_bucket(rec.client, h);
                self.dma_map_ref_buckets[b] = self.dma_map_ref_buckets[b].saturating_sub(1);
            }
        }
    }

    #[inline(never)]
    fn dma_map_push(&mut self, rec: DmaMapRecord) -> Option<usize> {
        let idx = self.dma_maps.insert(rec)?;
        self.dma_map_account_add(idx, &rec);
        Some(idx)
    }

    #[inline(never)]
    fn dma_map_set(&mut self, idx: usize, rec: DmaMapRecord) {
        if let Some(old) = self.dma_maps[idx].replace(rec) {
            self.dma_map_account_remove(idx, &old);
        }
        self.dma_map_account_add(idx, &rec);
    }

    #[inline(never)]
    fn dma_map_clear(&mut self, idx: usize) -> Option<DmaMapRecord> {
        let old = self.dma_maps.clear_slot(idx)?;
        self.dma_map_account_remove(idx, &old);
        Some(old)
    }

    /// Binds a live `DmaMapRecord` to its resolved GA10x root `(space_pdb, space_id)` after
    /// lazy implicit Device default VA-space creation in `post_map_memory_dma`.
    pub fn bind_dma_map_space(
        &mut self,
        client: u32,
        dma: u32,
        memory: u32,
        va: u64,
        space_pdb: u64,
        space_id: u64,
    ) {
        if space_pdb == 0 || !self.dma_maps_active_may_ref(client, dma) {
            return;
        }
        let target = if client != 0
            && dma != 0
            && self.dma_maps_dma_live > 0
            && self.dma_maps_by_dma.is_active()
        {
            self.dma_maps_by_dma.find(client, dma, |idx| {
                self.dma_maps[idx].is_some_and(|rec| {
                    !rec.pending_cleanup
                        && rec.client == client
                        && rec.dma == dma
                        && rec.va == va
                        && rec.size != 0
                        && (memory == 0 || rec.memory == memory)
                })
            })
        } else {
            self.dma_maps.iter().position(|slot| {
                slot.is_some_and(|rec| {
                    !rec.pending_cleanup
                        && rec.client == client
                        && rec.dma == dma
                        && rec.va == va
                        && rec.size != 0
                        && (memory == 0 || rec.memory == memory)
                })
            })
        };
        if let Some(idx) = target {
            if let Some(mut rec) = self.dma_maps[idx] {
                rec.space_pdb = space_pdb;
                if space_id != 0 {
                    rec.space_id = space_id;
                }
                self.dma_map_set(idx, rec);
            }
        }
    }

    /// Returns `true` if any live DMA mapping or pending cleanup still references
    /// page-directory root `pdb`.
    pub fn has_pdb_references(&self, pdb: u64) -> bool {
        if pdb == 0 || self.dma_maps_live == 0 {
            return false;
        }
        self.dma_maps.iter().flatten().any(|r| r.space_pdb == pdb)
    }

    /// Records the page directory for any `0x90f1` space (including GSP-RM SplitVAS)
    /// and synchronizes any duplicated aliases sharing the same VA-space identity.
    pub fn set_split_vas_directory(
        &mut self,
        client: u32,
        handle: u32,
        directory: Option<PageDir>,
    ) -> NvStatus {
        let Some(space_id) = self.find_space_entry(client, handle).map(|e| e.space_id) else {
            return status::OBJECT_NOT_FOUND;
        };
        for entry in self.spaces.iter_mut().flatten() {
            if entry.space_id == space_id {
                entry.directory = directory;
            }
        }
        let gpu = self
            .find(client, handle)
            .map(|e| e.gpu_id)
            .or_else(|| self.ancestor_device(client, handle).map(|d| d.gpu_id))
            .unwrap_or(0);
        self.refresh_virtual_roots_for_space(gpu, space_id);
        status::OK
    }
    /// Records the page directory for a Device (`0x80`) default VA space (`hVASpace == 0`)
    /// and propagates it to all Devices sharing the same nonzero `default_space_id` on that GPU.
    pub fn set_device_default_directory(
        &mut self,
        client: u32,
        handle: u32,
        directory: Option<PageDir>,
    ) -> NvStatus {
        let Some((gpu_id, space_id)) = self
            .find_device(client, handle)
            .map(|entry| (entry.gpu_id, entry.default_space_id))
        else {
            return status::OBJECT_NOT_FOUND;
        };
        for entry in self.entries.iter_mut().flatten() {
            if entry.kind == Kind::Device
                && ((entry.client == client && entry.handle == handle)
                    || (space_id != 0
                        && entry.gpu_id == gpu_id
                        && entry.default_space_id == space_id))
            {
                entry.default_pdb = directory;
            }
        }
        if space_id != 0 {
            self.refresh_virtual_roots_for_space(gpu_id, space_id);
        } else {
            self.refresh_virtual_roots_for_client(client);
        }
        status::OK
    }
    /// Returns `(default_space_id, default_pdb)` of an existing Device owned by `share_client`
    /// on `gpu_id` (used when another client allocates a Device with `hClientShare` pointing at it).
    pub fn shared_device_default_space(
        &self,
        share_client: u32,
        gpu_id: u32,
    ) -> Option<(u64, Option<PageDir>)> {
        self.shared_device_with_default_space(share_client, gpu_id)
            .map(|e| (e.default_space_id, e.default_pdb))
    }

    fn shared_device_with_default_space(&self, share_client: u32, gpu_id: u32) -> Option<&Entry> {
        if self.devices_live == 0 {
            return None;
        }
        if self.device_by_client_index.is_active() {
            let mut lowest: Option<usize> = None;
            self.device_by_client_index.find(share_client, 0, |slot| {
                if self.entries[slot].is_some_and(|e| {
                    e.client == share_client
                        && e.kind == Kind::Device
                        && e.gpu_id == gpu_id
                        && e.default_space_id != 0
                }) {
                    lowest = Some(lowest.map_or(slot, |l| l.min(slot)));
                }
                false
            });
            return self.entries[lowest?].as_ref();
        }
        self.entries.iter().flatten().find(|e| {
            e.client == share_client
                && e.kind == Kind::Device
                && e.gpu_id == gpu_id
                && e.default_space_id != 0
        })
    }
    /// Visits every live (non-pending) `DmaMapRecord` owned by `client` referencing `handle`
    /// as the virtual DMA object, memory handle, or resolved backing memory handle.
    pub fn for_each_dma_map_for_handle(
        &self,
        client: u32,
        handle: u32,
        mut f: impl FnMut(&DmaMapRecord),
    ) {
        for rec in self.dma_maps.iter().flatten() {
            if !rec.pending_cleanup
                && rec.client == client
                && (rec.dma == handle || rec.memory == handle || rec.resolved_mem == handle)
            {
                f(rec);
            }
        }
    }
    /// Returns the Device (`0x80`) default VA space page directory, if recorded.
    pub fn device_default_directory(&self, client: u32, handle: u32) -> Option<PageDir> {
        self.find_device(client, handle)
            .and_then(|entry| entry.default_pdb)
    }
    /// The page directory recorded for an address space (`None`: none, or no such space).
    pub fn page_directory(&self, client: u32, handle: u32) -> Option<PageDir> {
        self.space_directory(client, handle)
    }
    /// Whether the `0x90f1` VA space `(client, handle)` may become the GPU VA space of the UVM
    /// GPU `gpu_id`: `nvGpuOpsDupAddressSpace` refuses a space of another device with
    /// `NV_ERR_OTHER_DEVICE_FOUND` (ogkm `nv_gpu_ops.c:2816-2817`). A page tree built for one GPU
    /// must never become the PDB of another GPU's space.
    pub fn uvm_space_on_gpu(&self, client: u32, handle: u32, gpu_id: u32) -> NvStatus {
        match self.find(client, handle) {
            None => status::OBJECT_NOT_FOUND,
            Some(entry) if entry.kind != Kind::VaSpace => status::INVALID_OBJECT_HANDLE,
            // 0: no GPU (unknown minor, or a space bound to none) never matches
            Some(entry) if gpu_id == 0 || entry.gpu_id != gpu_id => {
                crate::uvm::status::OTHER_DEVICE_FOUND
            }
            Some(_) => status::OK,
        }
    }
    pub fn page_directory_in_use(&self, space_id: u64, address: u64, sysmem: bool) -> bool {
        self.spaces.iter().flatten().any(|entry| {
            entry.space_id == space_id
                && entry
                    .directory
                    .is_some_and(|dir| dir.sysmem == sysmem && dir.address == address)
        })
    }
    /// Whether the page directory at `address` in that aperture is still the directory of a handle of
    /// `space_id` or of a channel on `gpu`.
    pub fn root_in_use(&self, space_id: u64, gpu: u32, address: u64, sysmem: bool) -> bool {
        self.page_directory_in_use(space_id, address, sysmem)
            || self.channels.root_in_use(gpu, address, sysmem)
    }

    /// Records (or with `None` forgets) the page directory of an externally owned
    /// address space across every live handle sharing its `space_id`: what
    /// `gvaspaceExternalRootDirCommit` `_nv034568rm` and
    /// `gvaspaceExternalRootDirRevoke` `_nv034570rm` leave in the space. The UVM side
    /// calls this from its `set_page_directory` and `unset_page_directory`; a context
    /// share or a channel in the space needs the directory (`rmapi::channel`).
    pub fn set_page_directory(
        &mut self,
        client: u32,
        handle: u32,
        directory: Option<PageDir>,
    ) -> NvStatus {
        let Some((space, space_id)) = self
            .find_space_entry(client, handle)
            .map(|entry| (entry.space, entry.space_id))
        else {
            return status::OBJECT_NOT_FOUND;
        };
        match space {
            Constructed::New(space) if space.externally_owned => {
                for entry in self.spaces.iter_mut().flatten() {
                    if entry.space_id == space_id {
                        entry.directory = directory;
                    }
                }
                let gpu = self
                    .find(client, handle)
                    .map(|e| e.gpu_id)
                    .or_else(|| self.ancestor_device(client, handle).map(|d| d.gpu_id))
                    .unwrap_or(0);
                self.refresh_virtual_roots_for_space(gpu, space_id);
                status::OK
            }
            _ => status::INVALID_ARGUMENT,
        }
    }
    /// The device at or above an object.
    pub fn ancestor_device(&self, client: u32, handle: u32) -> Option<Entry> {
        let mut entry = self.find(client, handle)?;
        for _ in 0..8 {
            if entry.kind == Kind::Device {
                return Some(entry);
            }
            entry = self.find(client, entry.parent)?;
        }
        None
    }
    fn p2p_mut(&mut self, client: u32, handle: u32) -> Option<&mut P2p> {
        self.p2p
            .iter_mut()
            .flatten()
            .find(|entry| entry.client == client && entry.handle == handle)
            .map(|entry| &mut entry.state)
    }
    /// Allocates a unique non-overlapping GPU VA for dynamic `NV01_MEMORY_VIRTUAL` (`0x70`)
    /// / `NVOS46` (`DMA_OFFSET_FIXED_FALSE` with `in_va == 0`) and compute `SMSKED_MESSAGE`
    /// mappings, avoiding all existing `dma_maps`, `Backing::Virtual`, and matching
    /// `Backing::QuarantinedVirtual` allocations.
    pub fn alloc_space_dma_va(
        &self,
        gpu: u32,
        space_pdb: u64,
        space_id: u64,
        size: u64,
        align: u64,
    ) -> u64 {
        let align = align.max(0x1_0000);
        let len = size.max(0x1000).div_ceil(0x1000) * 0x1000;
        let mut cand = 0x40_0000_0000u64;
        loop {
            let cand_end = cand.saturating_add(len - 1);
            let mut next_cand: Option<u64> = None;
            for rec in self.dma_maps.iter().flatten() {
                if dma_record_matches_space(rec, gpu, space_pdb, space_id) && rec.size != 0 {
                    let r_end = rec.va.saturating_add(rec.size - 1);
                    if cand <= r_end && cand_end >= rec.va {
                        let bumped =
                            (r_end.saturating_add(1).saturating_add(align - 1)) & !(align - 1);
                        if bumped > cand {
                            next_cand = Some(next_cand.map_or(bumped, |n| n.max(bumped)));
                        }
                    }
                }
            }
            for obj in self.memory.objects.iter().flatten() {
                if obj.gpu == gpu {
                    let ext_opt = match obj.backing {
                        Backing::Virtual {
                            range: Some(ext), ..
                        } => Some(ext),
                        Backing::QuarantinedVirtual {
                            space_pdb: q_pdb,
                            space_id: q_sid,
                            range: ext,
                        } if memory::hw_space_matches(
                            obj.gpu, q_pdb, q_sid, gpu, space_pdb, space_id,
                        ) =>
                        {
                            Some(ext)
                        }
                        _ => None,
                    };
                    if let Some(ext) = ext_opt {
                        if cand <= ext.last && cand_end >= ext.base {
                            let bumped = (ext.last.saturating_add(1).saturating_add(align - 1))
                                & !(align - 1);
                            if bumped > cand {
                                next_cand = Some(next_cand.map_or(bumped, |n| n.max(bumped)));
                            }
                        }
                    }
                }
            }
            match next_cand {
                Some(b) => cand = b,
                None => return cand,
            }
        }
    }
    pub(super) fn has_overlapping_quarantined_va(
        &self,
        gpu: u32,
        space_pdb: u64,
        space_id: u64,
        va: u64,
        end: u64,
    ) -> bool {
        va < end
            && self.memory.objects.iter().flatten().any(|obj| {
                matches!(
                    obj.backing,
                    Backing::QuarantinedVirtual {
                        space_pdb: q_pdb,
                        space_id: q_sid,
                        range,
                    } if memory::hw_space_matches(obj.gpu, q_pdb, q_sid, gpu, space_pdb, space_id)
                        && va <= range.last
                        && range.base < end
                )
            })
    }

    #[inline(always)]
    fn dma_map_ref_bucket(client: u32, handle: u32) -> usize {
        let h = client
            .wrapping_mul(0x9e37_79b1)
            .wrapping_add(handle.wrapping_mul(0x85eb_ca77));
        ((h ^ (h >> 16)) as usize) & (DMA_MAP_REF_BUCKETS - 1)
    }

    fn dma_map_refs_ensure(&mut self) -> bool {
        if self.dma_map_refs_disabled {
            return false;
        }
        if self.dma_map_ref_buckets.is_empty() {
            for _ in 0..DMA_MAP_REF_BUCKETS {
                if !self.dma_map_ref_buckets.try_push(0) {
                    self.dma_map_refs_disabled = true;
                    return false;
                }
            }
        }
        self.dma_map_ref_buckets.len() == DMA_MAP_REF_BUCKETS
    }

    #[inline]
    fn dma_maps_active_may_ref(&self, client: u32, handle: u32) -> bool {
        if self.dma_maps_live <= self.dma_maps_pending || client == 0 {
            return false;
        }
        // `map_memory_dma` accepts `hDma == 0` with a valid client/Device/backing handle; zero
        // handles are not bucket-indexed, so fall back to a conservative scan when any active
        // mapping exists while keeping O(1) bucket lookup for non-zero keys.
        if handle == 0 {
            return true;
        }
        if self.dma_map_refs_disabled || self.dma_map_ref_buckets.len() != DMA_MAP_REF_BUCKETS {
            return true;
        }
        self.dma_map_ref_buckets[Self::dma_map_ref_bucket(client, handle)] > 0
    }

    /// Reserves a `dma_maps` slot for `(client, dma, memory, va)` before modifying page tables.
    /// Rejects any overlapping interval in the same `(gpu, space_pdb, space_id)` (including
    /// `Backing::QuarantinedVirtual` extents) or `(client, dma)` unless it is an exact same-key,
    /// same-size non-cleanup remap.
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    pub fn reserve_dma_map(
        &mut self,
        client: u32,
        dma: u32,
        memory: u32,
        gpu: u32,
        space_pdb: u64,
        space_id: u64,
        va: u64,
        size: u64,
    ) -> Result<(), NvStatus> {
        let end = va.checked_add(size).ok_or(status::INVALID_ARGUMENT)?;
        if self.has_overlapping_quarantined_va(gpu, space_pdb, space_id, va, end) {
            return Err(status::INVALID_ARGUMENT);
        }
        let mut exact_match = false;
        for slot in self.dma_maps.iter().flatten() {
            if slot.size == 0 {
                if !slot.pending_cleanup
                    && slot.client == client
                    && slot.dma == dma
                    && slot.memory == memory
                    && slot.va == va
                    && slot.gpu == gpu
                    && slot.space_pdb == space_pdb
                    && slot.space_id == space_id
                {
                    exact_match = true;
                }
                continue;
            }
            let same_space = dma_record_matches_space(slot, gpu, space_pdb, space_id)
                || (slot.client != 0 && slot.client == client && slot.dma == dma);
            if !same_space {
                continue;
            }
            let s_end = slot.va.saturating_add(slot.size);
            if slot.va < end && s_end > va {
                if !slot.pending_cleanup
                    && slot.client == client
                    && slot.dma == dma
                    && slot.memory == memory
                    && slot.va == va
                    && slot.size == size
                    && slot.gpu == gpu
                    && slot.space_pdb == space_pdb
                    && slot.space_id == space_id
                {
                    exact_match = true;
                } else {
                    return Err(status::INVALID_ARGUMENT);
                }
            }
        }
        if exact_match {
            return Ok(());
        }
        if self
            .dma_map_push(DmaMapRecord {
                client,
                dma,
                memory,
                resolved_mem: 0,
                gpu,
                space_pdb,
                space_id,
                va,
                size: 0,
                phys_gpu: 0,
                phys_size: 0,
                phys_backing: None,
                pending_cleanup: false,
                hw_mapped: false,
                mem_mapper_cleanup: false,
                dma_sparse: false,
            })
            .is_none()
        {
            return Err(status::INSUFFICIENT_RESOURCES);
        }
        Ok(())
    }
    /// Releases a `size == 0` reservation made by [`Self::reserve_dma_map`] if the mapping
    /// failed before committing; leaves any existing committed mapping intact.
    pub fn cancel_dma_map(&mut self, client: u32, dma: u32, va: u64) {
        if !self.dma_maps_active_may_ref(client, dma) {
            return;
        }
        for idx in 0..self.dma_maps.len() {
            if self.dma_maps[idx].is_some_and(|r| {
                !r.pending_cleanup
                    && r.client == client
                    && r.dma == dma
                    && r.va == va
                    && r.size == 0
            }) {
                let _ = self.dma_map_clear(idx);
                return;
            }
        }
    }
    #[inline(never)]
    pub fn record_dma_map(&mut self, rec: DmaMapRecord) -> Result<Option<DmaMapRecord>, NvStatus> {
        if rec.size == 0 && !rec.pending_cleanup {
            self.cancel_dma_map(rec.client, rec.dma, rec.va);
            return Ok(None);
        }
        let mut demote_idx = None;
        if !rec.pending_cleanup {
            let end = rec
                .va
                .checked_add(rec.size)
                .ok_or(status::INVALID_ARGUMENT)?;
            if self.dma_maps_live > 0 {
                for existing in self.dma_maps.iter().flatten() {
                    if existing.size == 0 {
                        continue;
                    }
                    let same_space =
                        dma_record_matches_space(existing, rec.gpu, rec.space_pdb, rec.space_id)
                            || (existing.client != 0
                                && existing.client == rec.client
                                && existing.dma == rec.dma);
                    if !same_space {
                        continue;
                    }
                    let e_end = existing.va.saturating_add(existing.size);
                    if existing.va < end && e_end > rec.va {
                        let exact = !existing.pending_cleanup
                            && existing.client == rec.client
                            && existing.dma == rec.dma
                            && existing.memory == rec.memory
                            && existing.va == rec.va
                            && existing.size == rec.size
                            && existing.gpu == rec.gpu
                            && existing.space_pdb == rec.space_pdb
                            && existing.space_id == rec.space_id;
                        if !exact {
                            return Err(status::INVALID_ARGUMENT);
                        }
                    }
                }
                for idx in 0..self.dma_maps.len() {
                    if let Some(existing) = self.dma_maps[idx] {
                        if !existing.pending_cleanup
                            && existing.client == rec.client
                            && existing.dma == rec.dma
                            && existing.memory == rec.memory
                            && existing.va == rec.va
                            && existing.gpu == rec.gpu
                            && existing.space_pdb == rec.space_pdb
                            && existing.space_id == rec.space_id
                        {
                            self.dma_map_set(idx, rec);
                            return Ok(Some(existing));
                        }
                    }
                }
            }
        } else if rec.size != 0 {
            let end = rec
                .va
                .checked_add(rec.size)
                .ok_or(status::INVALID_ARGUMENT)?;
            if self.dma_maps_live > self.dma_maps_pending {
                for idx in 0..self.dma_maps.len() {
                    if let Some(existing) = self.dma_maps[idx] {
                        let same_space = dma_record_matches_space(
                            &existing,
                            rec.gpu,
                            rec.space_pdb,
                            rec.space_id,
                        );
                        if !existing.pending_cleanup
                            && existing.size != 0
                            && same_space
                            && existing.va < end
                            && existing.va.saturating_add(existing.size) > rec.va
                        {
                            let existing_end = existing.va.saturating_add(existing.size);
                            let merged_va = existing.va.min(rec.va);
                            let merged_size = existing_end.max(end).saturating_sub(merged_va);
                            let same_backing = existing.phys_backing.is_none()
                                || existing.phys_backing == rec.phys_backing;
                            if same_backing {
                                self.dma_map_set(
                                    idx,
                                    DmaMapRecord {
                                        va: merged_va,
                                        size: merged_size,
                                        ..rec
                                    },
                                );
                                return Ok(Some(existing));
                            } else {
                                // Distinct backings: defer demoting `existing` until `dma_map_push`
                                // succeeds so `INSUFFICIENT_RESOURCES` never partially mutates state.
                                demote_idx = Some(idx);
                                break;
                            }
                        }
                    }
                }
            }
        }
        #[cfg(test)]
        if self.fail_dma_map_record {
            return Err(status::INSUFFICIENT_RESOURCES);
        }
        if self.dma_map_push(rec).is_none() {
            return Err(status::INSUFFICIENT_RESOURCES);
        }
        if let Some(idx) = demote_idx {
            if let Some(mut existing) = self.dma_maps[idx] {
                // Keep `existing`'s full span and backing pin in its own pending-cleanup record
                // alongside `rec` so neither untouched extents nor either backing pin is leaked.
                existing.pending_cleanup = true;
                existing.memory = 0;
                existing.resolved_mem = 0;
                if !existing.dma_sparse {
                    existing.client = 0;
                    existing.dma = 0;
                }
                self.dma_map_set(idx, existing);
            }
        }
        Ok(None)
    }
    /// Demotes a live `DmaMapRecord` in place to `pending_cleanup` (reusing its existing slab slot
    /// so it cannot fail with OOM) while expanding its span to at least `full_span`.
    #[inline(never)]
    pub fn demote_dma_map_pending(
        &mut self,
        old: &DmaMapRecord,
        full_span: u64,
        hw_mapped: bool,
    ) -> bool {
        if self.dma_maps_live <= self.dma_maps_pending {
            return false;
        }
        for idx in 0..self.dma_maps.len() {
            if let Some(mut rec) = self.dma_maps[idx] {
                if !rec.pending_cleanup
                    && rec.client == old.client
                    && rec.dma == old.dma
                    && rec.memory == old.memory
                    && rec.gpu == old.gpu
                    && rec.space_pdb == old.space_pdb
                    && rec.space_id == old.space_id
                    && rec.va == old.va
                    && rec.size == old.size
                {
                    rec.pending_cleanup = true;
                    rec.memory = 0;
                    rec.resolved_mem = 0;
                    rec.size = rec.size.max(full_span);
                    rec.hw_mapped |= hw_mapped;
                    if !rec.dma_sparse {
                        rec.client = 0;
                        rec.dma = 0;
                    }
                    self.dma_map_set(idx, rec);
                    return true;
                }
            }
        }
        false
    }
    /// Returns `Some((other_client, other_handle))` if another live (non-orphan) memory handle
    /// besides `(client, handle)` shares the same `FLAG_SPARSE` `Backing::Virtual` reservation
    /// `(gpu, space_pdb, space_id, ext)`.
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    pub fn has_other_sparse_virtual_ref(
        &self,
        client: u32,
        handle: u32,
        gpu: u32,
        space: u32,
        space_pdb: u64,
        space_id: u64,
        ext: memory::Extent,
        is_duped: bool,
    ) -> Option<(u32, u32)> {
        let target_explicit_new = self
            .find_space_entry(client, space)
            .is_some_and(|e| matches!(e.space, Constructed::New(_)));
        self.memory.has_other_sparse_virtual_stamped(
            client,
            handle,
            gpu,
            ext,
            |other_c, other_h, other_s, other_d, stamp| {
                let resolved = if stamp.stamped {
                    stamp.valid.then_some((
                        stamp.gpu,
                        stamp.explicit_new,
                        stamp.space_pdb,
                        stamp.space_id,
                    ))
                } else {
                    resolve_hw_root_in(
                        &self.spaces,
                        &self.space_index,
                        self.spaces_live,
                        &self.entries,
                        &self.entry_index,
                        &self.device_by_client_index,
                        self.devices_live,
                        other_c,
                        other_h,
                        gpu,
                        other_s,
                        None,
                    )
                };
                if let Some((o_gpu, o_explicit_new, o_pdb, o_sid)) = resolved {
                    if hw_root_matches(
                        o_gpu,
                        o_explicit_new,
                        o_pdb,
                        o_sid,
                        gpu,
                        target_explicit_new,
                        space_pdb,
                        space_id,
                    ) {
                        return true;
                    }
                }
                let other_sid = if stamp.stamped && stamp.valid {
                    stamp.space_id
                } else {
                    self.resolve_space_id(other_c, other_s, 0, other_h)
                };
                if other_c == client
                    && other_s == space
                    && (other_s != 0 || space_id == 0 || other_sid == 0)
                {
                    return true;
                }
                if (other_d || is_duped)
                    && other_s == space
                    && other_s != 0
                    && self.space_id_of(other_c, other_s) == 0
                {
                    return true;
                }
                false
            },
        )
    }
    #[allow(clippy::too_many_arguments)]
    pub(super) fn has_overlapping_dma_map_in_space(
        &self,
        client: u32,
        dma: u32,
        gpu: u32,
        space_pdb: u64,
        space_id: u64,
        va: u64,
        end: u64,
        pending_cleanup: bool,
    ) -> bool {
        if pending_cleanup {
            if self.dma_maps_pending == 0 {
                return false;
            }
        } else if self.dma_maps_live <= self.dma_maps_pending {
            return false;
        }
        self.dma_maps.iter().flatten().any(|rec| {
            rec.pending_cleanup == pending_cleanup
                && rec.size != 0
                && (dma_record_matches_space(rec, gpu, space_pdb, space_id)
                    || (rec.client != 0 && rec.client == client && rec.dma == dma))
                && rec.va < end
                && rec.va.saturating_add(rec.size) > va
        })
    }

    pub(super) fn reserve_unconfirmed_dma_map(&mut self, record: DmaMapRecord) -> Option<usize> {
        #[cfg(test)]
        if self.fail_dma_map_record {
            return None;
        }
        self.dma_map_push(record)
    }

    pub(super) fn unconfirmed_dma_map_backing(&self, slot: usize) -> (u32, Backing) {
        let record = self.dma_maps[slot]
            .as_ref()
            .expect("reserved Memory Mapper MAP");
        (
            record.phys_gpu,
            record.phys_backing.expect("pinned MAP backing"),
        )
    }

    pub(super) fn discard_unconfirmed_dma_map(&mut self, slot: usize) {
        let _ = self.dma_map_clear(slot);
    }

    pub(super) fn commit_unconfirmed_dma_map(&mut self, slot: usize, size: u64, dma_sparse: bool) {
        let mut record = self.dma_maps[slot].expect("reserved Memory Mapper MAP");
        if !dma_sparse {
            record.client = 0;
            record.dma = 0;
        }
        record.size = size;
        record.hw_mapped = true;
        record.dma_sparse = dma_sparse;
        self.dma_map_set(slot, record);
    }

    pub fn has_overlapping_dma_map(&self, client: u32, dma: u32, va: u64, size: u64) -> bool {
        if size == 0 || self.dma_maps_live == 0 {
            return false;
        }
        let end = va.saturating_add(size);
        self.dma_maps.iter().flatten().any(|rec| {
            rec.client == client
                && rec.dma == dma
                && rec.size != 0
                && rec.va < end
                && rec.va.saturating_add(rec.size) > va
        })
    }
    pub fn find_dma_map(
        &self,
        client: u32,
        dma: u32,
        memory: u32,
        va: u64,
    ) -> Option<DmaMapRecord> {
        if !self.dma_maps_active_may_ref(client, dma) {
            return None;
        }
        self.dma_maps.iter().flatten().copied().find(|rec| {
            !rec.pending_cleanup
                && rec.client == client
                && rec.dma == dma
                && rec.va == va
                && rec.size != 0
                && (memory == 0 || rec.memory == memory)
        })
    }
    pub fn consume_dma_map(
        &mut self,
        client: u32,
        dma: u32,
        memory: u32,
        va: u64,
        size: u64,
    ) -> Option<(DmaMapRecord, bool)> {
        if !self.dma_maps_active_may_ref(client, dma) {
            return None;
        }
        let mut found = None;
        for idx in 0..self.dma_maps.len() {
            if let Some(rec) = self.dma_maps[idx] {
                if !rec.pending_cleanup
                    && rec.client == client
                    && rec.dma == dma
                    && rec.va == va
                    && rec.size != 0
                    && (memory == 0 || rec.memory == memory)
                {
                    let removed_full = size == 0 || size >= rec.size;
                    if removed_full {
                        let _ = self.dma_map_clear(idx);
                    } else {
                        self.dma_map_set(
                            idx,
                            DmaMapRecord {
                                va: rec.va.saturating_add(size),
                                size: rec.size.saturating_sub(size),
                                ..rec
                            },
                        );
                    }
                    found = Some((rec, removed_full));
                    break;
                }
            }
        }
        found
    }
    pub fn take_dma_map(
        &mut self,
        client: u32,
        dma: u32,
        va: u64,
        size: u64,
    ) -> Option<DmaMapRecord> {
        self.consume_dma_map(client, dma, 0, va, size)
            .map(|(r, _)| r)
    }
    /// The device above a device or subdevice entry.
    fn device_of(&self, entry: &Entry) -> Option<Entry> {
        match entry.kind {
            Kind::Device => Some(*entry),
            Kind::Subdevice => self.find(entry.client, entry.parent),
            _ => None,
        }
    }
    pub fn remove_entry(&mut self, client: u32, handle: u32) -> Option<Entry> {
        self.remove(client, handle)
    }
    pub fn has_client_gpu_backing_ref(&self, client: u32, gpu_id: u32) -> bool {
        if client == 0 || gpu_id == 0 || self.dma_maps_live == 0 {
            return false;
        }
        self.dma_maps
            .iter()
            .flatten()
            .any(|rec| rec.client == client && (rec.gpu == gpu_id || rec.phys_gpu == gpu_id))
    }
    pub fn remove_client(&mut self, os: &mut dyn OsMemory, client: u32) {
        if client == 0 {
            return;
        }
        if self.spaces_live > 0 {
            for idx in 0..self.spaces.len() {
                if self.spaces[idx].is_some_and(|entry| entry.client == client) {
                    let _ = self.clear_space_slot(idx);
                }
            }
        }
        if self.p2p_live > 0 {
            for idx in 0..self.p2p.len() {
                if self.p2p[idx].is_some_and(|entry| entry.client == client)
                    && self.p2p.clear_slot(idx).is_some()
                {
                    self.p2p_live = self.p2p_live.saturating_sub(1);
                }
            }
        }
        if self.p2p_links_live > 0 {
            for idx in 0..self.p2p_links.len() {
                if self.p2p_links[idx].is_some_and(|entry| entry.client == client)
                    && self.p2p_links.clear_slot(idx).is_some()
                {
                    self.p2p_links_live = self.p2p_links_live.saturating_sub(1);
                }
            }
        }
        for slot in self.cap_sessions.iter_mut() {
            if let Some(session) = *slot {
                if session.client == client {
                    *slot = None;
                    if session.token != 0 {
                        os.release_cap(session.token);
                    }
                }
            }
        }
        for idx in 0..self.entries.len() {
            if let Some(entry) = self.entries[idx] {
                if entry.client == client {
                    let _ = self.entries.clear_slot(idx);
                    self.entry_index.remove(entry.client, entry.handle, idx);
                    if entry.kind == Kind::Device {
                        self.device_by_client_index.remove(entry.client, 0, idx);
                        self.devices_live = self.devices_live.saturating_sub(1);
                    }
                }
            }
        }
    }
    pub fn remove_gpu(&mut self, gpu_id: u32) {
        self.remove_gpu_except(gpu_id, |_| false);
    }
    pub fn remove_gpu_except(
        &mut self,
        gpu_id: u32,
        mut should_skip_client: impl FnMut(u32) -> bool,
    ) {
        if gpu_id == 0 {
            return;
        }
        for idx in 0..self.entries.len() {
            if let Some(entry) = self.entries[idx] {
                if entry.gpu_id == gpu_id && !should_skip_client(entry.client) {
                    let _ = self.entries.clear_slot(idx);
                    self.entry_index.remove(entry.client, entry.handle, idx);
                    if entry.kind == Kind::Device {
                        self.device_by_client_index.remove(entry.client, 0, idx);
                        self.devices_live = self.devices_live.saturating_sub(1);
                    }
                    let (c, h) = (entry.client, entry.handle);
                    while let Some(s_slot) = self.space_slot(c, h) {
                        let _ = self.clear_space_slot(s_slot);
                    }
                }
            }
        }
    }
    fn remove(&mut self, client: u32, handle: u32) -> Option<Entry> {
        let entry = self.entry_slot(client, handle).and_then(|slot| {
            let entry = self.entries.clear_slot(slot)?;
            self.entry_index.remove(client, handle, slot);
            if entry.kind == Kind::Device {
                self.device_by_client_index.remove(client, 0, slot);
                self.devices_live = self.devices_live.saturating_sub(1);
            }
            Some(entry)
        });
        if entry.is_none_or(|e| e.kind != Kind::Memory) {
            let mut removed_sid = 0u64;
            while let Some(s_slot) = self.space_slot(client, handle) {
                if let Some(old) = self.clear_space_slot(s_slot) {
                    removed_sid = old.space_id;
                }
            }
            if removed_sid != 0 {
                let gpu = entry.map_or(0, |e| e.gpu_id);
                self.refresh_virtual_roots_for_space(gpu, removed_sid);
            }
            if let Some(dev) = entry.filter(|e| e.kind == Kind::Device) {
                if dev.default_space_id != 0 {
                    self.refresh_virtual_roots_for_space(dev.gpu_id, dev.default_space_id);
                } else if self.memory.has_zero_sid_virtuals() {
                    self.refresh_virtual_roots_for_client(client);
                }
            }
            if self.p2p_live > 0 {
                for idx in 0..self.p2p.len() {
                    if self.p2p[idx].is_some_and(|e| e.client == client && e.handle == handle)
                        && self.p2p.clear_slot(idx).is_some()
                    {
                        self.p2p_live = self.p2p_live.saturating_sub(1);
                    }
                }
            }
            if self.p2p_links_live > 0 {
                for idx in 0..self.p2p_links.len() {
                    if self.p2p_links[idx].is_some_and(|e| e.client == client && e.handle == handle)
                        && self.p2p_links.clear_slot(idx).is_some()
                    {
                        self.p2p_links_live = self.p2p_links_live.saturating_sub(1);
                    }
                }
            }
        }
        entry
    }
}

/// The space a device of VA mode 0 or 1 is constructed with, on its chip's format: what
/// stock's `pDevice->pVASpace` is, for the client's view and for the instance block alike.
fn device_default_space(gpus: &GpuTable, device: &Entry) -> VaSpace {
    gpus.facts(device.gpu_id)
        .map_or(VaSpace::DEVICE_DEFAULT, GpuFacts::default_space)
}

/// The other objects of a client as the channel classes look them up.
struct View<'a, A: RmAlloc> {
    entries: &'a [Option<Entry>],
    spaces: &'a [Option<SpaceEntry>],
    memory: &'a memory::Table<A>,
    /// The GPUs, for the default space of the device.
    gpus: &'a GpuTable,
    /// The device above the object of the request.
    device: Option<Entry>,
}

impl<A: RmAlloc> Resolver for View<'_, A> {
    fn space(&self, client: u32, handle: u32) -> Result<SpaceInfo, NvStatus> {
        if handle == 0 {
            // The default space of the device; a device in MULTIPLE_VASPACES mode has none.
            return match self.device {
                Some(device) if device.va_mode != 2 && device.va_plain => Ok(SpaceInfo {
                    handle: 0,
                    // The same space as the index-3 alias names. `kgmmuInstBlkVaLimitGet`
                    // writes `vaspaceGetVaLimit` of it at 0x208, so on a version 1 chip the
                    // limit is 40 bits for both selectors.
                    space: device_default_space(self.gpus, &device),
                    directory: None,
                }),
                _ => Err(status::INVALID_STATE),
            };
        }
        if handle == client {
            // The client's own object is not an address space.
            return Err(status::INVALID_OBJECT_HANDLE);
        }
        let entry = self
            .entries
            .iter()
            .flatten()
            .find(|entry| entry.client == client && entry.handle == handle)
            .ok_or(status::OBJECT_NOT_FOUND)?;
        if entry.kind != Kind::VaSpace {
            return Err(status::INVALID_OBJECT_HANDLE);
        }
        // A space of another GPU of the client is refused. Stock's lookup
        // (`vaspaceGetByHandleOrDeviceDefault`) does not compare GPUs; the first per-GPU
        // read of the space (`gvaspaceGetGpuState`) asserts for a GPU outside its
        // `gpuMask` and returns NULL, which `gvaspaceGetPageDirBase` then dereferences
        // for a space that is not externally owned. INVALID_STATE is the status
        // `kctxshareInitCommon` gives a space with no page directory for the GPU.
        if self
            .device
            .is_some_and(|device| device.gpu_id != entry.gpu_id)
        {
            return Err(status::INVALID_STATE);
        }
        let entry = self
            .spaces
            .iter()
            .flatten()
            .find(|entry| entry.client == client && entry.handle == handle)
            .ok_or(status::INVALID_STATE)?;
        Ok(SpaceInfo {
            handle,
            space: match entry.space {
                Constructed::New(space) | Constructed::DeviceDefault(space) => space,
            },
            directory: entry.directory,
        })
    }
    fn memory(&self, client: u32, handle: u32) -> Option<MemoryInfo> {
        let resolved = match self
            .entries
            .iter()
            .flatten()
            .find(|entry| entry.client == client && entry.handle == handle)
        {
            Some(entry) if entry.kind == Kind::ContextDma && entry.instance != 0 => entry.instance,
            _ => handle,
        };
        self.memory.find(client, resolved).map(|object| MemoryInfo {
            handle: resolved,
            size: object.size,
            backing: object.backing,
        })
    }
    fn exists(&self, client: u32, handle: u32) -> bool {
        handle == client
            || self
                .entries
                .iter()
                .flatten()
                .any(|entry| entry.client == client && entry.handle == handle)
    }
}

/// The class behaviour for one request: the object table and the GPUs it refers to.
pub struct Bound<'a, const N: usize, A: RmAlloc = DefaultAlloc> {
    pub classes: &'a mut GpuClasses<N, A>,
    pub gpus: &'a mut GpuTable,
    /// The operating-system side of memory objects.
    pub os: &'a mut dyn OsMemory,
    /// The hardware side of the channel classes.
    pub engine: &'a mut dyn Engine,
    /// The nested user buffer of a command that has one (0x80170d: the channel handles
    /// in, the channel ids out); empty when the adapter copied none.
    pub nested: &'a mut [u8],
}

/// Fault latch, then a scrubbed alloc. `Clean` is already zeroed. `Fallback` is the
/// synchronous path (scrubber down). A wait that times out returns
/// `INSUFFICIENT_RESOURCES` and leaves the spans to the running CE (stock
/// `_waitForPayload`). A clean stop CPU-zeros at most
/// [`channel::RECOVERY_ZERO_BYTES`] of pending spans per call and holds the gpu until
/// the last one, then re-arms; this call still returns the alloc error (stock step 17).
/// An unclean client holds the gpu and returns `INSUFFICIENT_RESOURCES`.
#[inline(never)]
pub fn grant_client_video<A: RmAlloc>(
    memory: &mut memory::Table<A>,
    engine: &mut dyn Engine,
    gpu_id: u32,
    block: &mut [u8],
    region: &memory::VideoRegion,
    turing_plus: bool,
) -> Result<memory::ScrubGrant, NvStatus> {
    // Dynamic BAR1 (#1272): retire what the hardware now allows, free the spans whose
    // pin is gone, then keep every placement below off the VRAM still pinned.
    channel::release_unpinned(memory, engine, gpu_id);
    memory.load_bar1_pins(engine, gpu_id)?;
    if matches!(
        channel::settle_scrub_fault(memory, engine, gpu_id),
        channel::ScrubSettle::Held
    ) {
        return Err(status::INSUFFICIENT_RESOURCES);
    }
    if memory.video_held(gpu_id) {
        return Err(status::INSUFFICIENT_RESOURCES);
    }
    if !engine.video_scrub_active(gpu_id) {
        let video = memory.video_alloc_for_arch(gpu_id, block, region, turing_plus)?;
        return Ok(memory::ScrubGrant::Fallback(video));
    }
    match memory.alloc_video_scrubbed(gpu_id, block, region, turing_plus, &mut |wait| match wait {
        None => match engine.video_scrub_sample(gpu_id) {
            Some(seq) => Some(seq),
            None => {
                engine.video_scrub_retire(gpu_id);
                None
            }
        },
        Some(seq) => (engine.video_scrub_wait(gpu_id, seq) == status::OK).then_some(seq),
    }) {
        Ok(grant) => Ok(grant),
        Err(st) => {
            let _ = channel::settle_scrub_fault(memory, engine, gpu_id);
            Err(st)
        }
    }
}

impl<const N: usize, A: RmAlloc> Bound<'_, N, A> {
    /// Device: the allocation prologue `_nv054074rm`, then the constructor `_nv022139rm`.
    fn device(&mut self, object: &ObjectRef, params: &[u8], scope: &Scope) -> NvStatus {
        // Prologue: the device class needs its parameter block and a GPU that
        // gpumgrGetGpu returns (an initialized one) for the device instance.
        if params.len() < 56 {
            return status::INVALID_ARGUMENT;
        }
        let instance = get(params, 0);
        if instance > MAX_DEVICE_INSTANCE {
            return status::INVALID_ARGUMENT;
        }
        // gpumgrGetDeviceGpuMask of an unused instance is empty and the original then
        // looks at GPU instance 0.
        let prologue = self
            .gpus
            .attached_device(instance)
            .or_else(|| self.gpus.attached_instance(0));
        if prologue.is_none() {
            return status::INVALID_STATE;
        }
        let share = get(params, 4);
        let flags = get(params, 16);
        let (va_size, va_start, va_limit) = (quad(params, 24), quad(params, 32), quad(params, 40));
        if flags & DEVICE_FLAG_RESTRICT_RANGE != 0 && (va_limit < va_start || va_limit == 0) {
            return status::INVALID_ARGUMENT;
        }
        let Some(gpu_id) = self.gpus.attached_device(instance) else {
            return status::INVALID_CLASS;
        };
        if share != 0 && share != object.client {
            match (scope.owner_of)(share) {
                None => return status::INVALID_OBJECT_HANDLE,
                Some(owner) if owner != scope.caller.owner => return status::INVALID_CLIENT,
                Some(_) => {}
            }
        }
        if flags & DEVICE_FLAG_VASPACE_SIZE != 0 && va_size == 0 {
            return status::INVALID_ARGUMENT;
        }
        if flags & DEVICE_FLAG_4000 != 0 && flags & DEVICE_FLAG_2000 == 0 {
            return status::INVALID_ARGUMENT;
        }
        // osIsGpuAccessible: the calling process holds the GPU's device node open. The
        // original asks this of every caller that is not kernel-privileged.
        if !self.gpus.accessible(gpu_id, scope.caller) {
            return status::INSUFFICIENT_PERMISSIONS;
        }
        let no_bounds = va_size == 0 && va_start == 0 && va_limit == 0;
        let va_plain = flags == 0 && no_bounds;
        let default_geometry = no_bounds && flags & !DEVICE_FLAG_RETRY_PTE_ALLOC_IN_SYS == 0;
        let (default_space_id, default_pdb, default_va_geometry) =
            if share != 0 && share != object.client {
                self.classes
                    .shared_device_with_default_space(share, gpu_id)
                    .map(|owner| {
                        (
                            owner.default_space_id,
                            owner.default_pdb,
                            default_geometry && owner.default_va_geometry,
                        )
                    })
                    .unwrap_or_else(|| (self.classes.alloc_space_id(), None, va_plain))
            } else {
                // hClientShare == 0 names the GPU's global space, not this device's own space.
                let known_geometry = va_plain || (share == object.client && default_geometry);
                (self.classes.alloc_space_id(), None, known_geometry)
            };
        self.classes.insert(Entry {
            client: object.client,
            handle: object.handle,
            parent: object.parent,
            kind: Kind::Device,
            gpu_id,
            instance,
            cache_instance: self.gpus.instance_of(gpu_id).map(|instance| instance as u8),
            watchdog: Requests::default(),
            resource_locks: [0; 3],
            va_mode: get(params, 48),
            va_plain,
            default_va_geometry,
            dma_offset: 0,
            dma_limit: 0,
            default_pdb,
            default_space_id,
            ctxdma_flags: 0,
            ctxdma_offset: 0,
            ctxdma_limit: 0,
            is_notifier: false,
        })
    }

    /// Subdevice (`_nv057381rm`): an instance below 8 that the device does not have yet.
    fn subdevice(&mut self, object: &ObjectRef, params: &[u8]) -> NvStatus {
        let Some(device) = self.classes.find(object.client, object.parent) else {
            return status::INVALID_OBJECT_PARENT;
        };
        let instance = if params.len() >= 4 { get(params, 0) } else { 0 };
        if instance >= MAX_SUBDEVICES {
            return status::INVALID_CLASS;
        }
        let duplicate = self.classes.entries.iter().flatten().any(|entry| {
            entry.kind == Kind::Subdevice
                && entry.client == object.client
                && entry.parent == object.parent
                && entry.instance == instance
        });
        if duplicate {
            return status::INSUFFICIENT_RESOURCES;
        }
        self.classes.insert(Entry {
            client: object.client,
            handle: object.handle,
            parent: object.parent,
            kind: Kind::Subdevice,
            gpu_id: device.gpu_id,
            instance,
            cache_instance: device.cache_instance,
            watchdog: Requests::default(),
            resource_locks: [0; 3],
            va_mode: 0,
            va_plain: false,
            default_va_geometry: false,
            dma_offset: 0,
            dma_limit: 0,
            default_pdb: None,
            default_space_id: 0,
            ctxdma_flags: 0,
            ctxdma_offset: 0,
            ctxdma_limit: 0,
            is_notifier: false,
        })
    }

    /// 0x90f1 under a device or a subdevice (`vaspace::construct`).
    fn va_space(&mut self, object: &ObjectRef, params: &mut [u8]) -> NvStatus {
        let Some(device) = self
            .classes
            .find(object.client, object.parent)
            .and_then(|parent| self.classes.device_of(&parent))
        else {
            return status::INVALID_OBJECT_PARENT;
        };
        let Some((format, default_space)) = self
            .gpus
            .facts_mut(device.gpu_id)
            .filter(|facts| facts.boot0 != 0)
            .map(|facts| (facts.mmu_format(), facts.default_space()))
        else {
            return status::NOT_SUPPORTED;
        };
        let default = (device.va_mode != 2 && device.va_plain).then_some(default_space);
        if get(params, 0) == 3 && device.va_mode != 2 && !device.va_plain {
            return status::NOT_SUPPORTED;
        }
        let space = match vaspace::construct(
            params,
            device.va_mode,
            default.as_ref(),
            format,
            default_space.big_page,
        ) {
            Ok(space) => space,
            Err(status) => return status,
        };
        let space_id = if matches!(space, Constructed::DeviceDefault(_)) {
            device.default_space_id
        } else {
            self.classes.alloc_space_id()
        };
        if let Err(st) = self.classes.insert_space_entry(SpaceEntry {
            client: object.client,
            handle: object.handle,
            space_id,
            space,
            directory: None,
        }) {
            return st;
        }
        let result = self.child(object, Kind::VaSpace);
        if result != status::OK {
            self.classes.remove(object.client, object.handle);
        }
        result
    }

    /// 0x503b (`NV50_P2P`, `NV503B_ALLOC_PARAMETERS`, 72 bytes; `_nv049876rm`).
    fn p2p_object(&mut self, object: &ObjectRef, params: &mut [u8]) -> NvStatus {
        if params.len() < 72 {
            return status::INVALID_ARGUMENT;
        }
        let sub_a = get(params, 0);
        let sub_b = get(params, 4);
        let peer_mask_a = get(params, 8);
        let peer_mask_b = get(params, 12);
        let flags = get(params, 28);
        let egm_mask_a = get(params, 32);
        let egm_mask_b = get(params, 36);
        let Some(entry_a) = self
            .classes
            .find(object.client, sub_a)
            .filter(|e| e.kind == Kind::Subdevice)
        else {
            return status::INVALID_ARGUMENT;
        };
        let Some(entry_b) = self
            .classes
            .find(object.client, sub_b)
            .filter(|e| e.kind == Kind::Subdevice)
        else {
            return status::INVALID_ARGUMENT;
        };
        for mask in [peer_mask_a, peer_mask_b, egm_mask_a, egm_mask_b] {
            if mask != 0 && (mask & (mask - 1)) != 0 {
                return status::INVALID_ARGUMENT;
            }
        }
        if sub_a == sub_b && (egm_mask_a != egm_mask_b || peer_mask_a != peer_mask_b) {
            return status::INVALID_ARGUMENT;
        }
        if (flags & 1) != 0 {
            return status::INVALID_ARGUMENT;
        }
        let (gpu_a, gpu_b) = (entry_a.gpu_id, entry_b.gpu_id);
        if gpu_a != gpu_b
            && !crate::rmapi::client::SystemView::has_reciprocal_nvlink(&*self.gpus, gpu_a, gpu_b)
            && !self.gpus.pcie_p2p_allowed_pair(gpu_a, gpu_b)
        {
            return status::NOT_SUPPORTED;
        }
        let dup = self.classes.p2p_links.iter().flatten().any(|link| {
            link.client == object.client
                && ((link.gpu_a == gpu_a && link.gpu_b == gpu_b)
                    || (link.gpu_a == gpu_b && link.gpu_b == gpu_a))
        });
        if dup {
            return status::INVALID_ARGUMENT;
        }
        let Some(slot) = self.classes.p2p_links.ensure_slot() else {
            return status::INSUFFICIENT_RESOURCES;
        };
        // Output fields initialized by `_nv049876rm` (piVar2[10..18]).
        put(params, 40, u32::MAX);
        put(params, 44, u32::MAX);
        put(params, 48, 0);
        put(params, 52, 0);
        put(params, 56, u32::MAX);
        put(params, 60, u32::MAX);
        put(params, 64, 0);
        put(params, 68, 0);
        *slot = Some(P2pLinkEntry {
            client: object.client,
            handle: object.handle,
            gpu_a,
            gpu_b,
        });
        self.classes.p2p_links_live += 1;
        let result = self.child(object, Kind::P2p);
        if result != status::OK {
            self.classes.remove(object.client, object.handle);
            return result;
        }
        if gpu_a != gpu_b {
            if let (Some(bar0_a), Some(bar1_a), Some(bar0_b), Some(bar1_b)) = (
                self.gpus.bar0_phys(gpu_a),
                self.gpus.bar1_phys(gpu_a),
                self.gpus.bar0_phys(gpu_b),
                self.gpus.bar1_phys(gpu_b),
            ) {
                if let Some((peer_a, peer_b)) = self
                    .engine
                    .p2p_mailbox_setup(gpu_a, bar0_a, bar1_a, gpu_b, bar0_b, bar1_b)
                {
                    put(params, 8, 1u32 << peer_a);
                    put(params, 12, 1u32 << peer_b);
                }
            }
        }
        result
    }

    /// 0x503c under a subdevice (`_nv059452rm`).
    fn third_party_p2p(&mut self, object: &ObjectRef, params: &[u8]) -> NvStatus {
        let result = vaspace::p2p_type(params);
        if result != status::OK {
            return result;
        }
        let Some(slot) = self.classes.p2p.ensure_slot() else {
            return status::INSUFFICIENT_RESOURCES;
        };
        *slot = Some(P2pEntry {
            client: object.client,
            handle: object.handle,
            state: P2p::new(),
        });
        self.classes.p2p_live += 1;
        let result = self.child(object, Kind::ThirdPartyP2p);
        if result != status::OK {
            self.classes.remove(object.client, object.handle);
        }
        result
    }

    /// 0x801806 on a device: the space named by the handle at +164, or the device's own.
    /// The format is that of the space's own GPU, as `gvaspaceGetVasInfo` takes it from the
    /// primary GPU of the space's `gpuMask`, not from the device the control names.
    fn va_caps(&self, device: &Entry, params: &mut [u8]) -> NvStatus {
        let handle = get(params, 164);
        let (space, gpu_id) = if handle == 0 {
            if device.va_mode == 2 {
                return status::INVALID_STATE;
            }
            if !device.default_va_geometry {
                return status::NOT_SUPPORTED;
            }
            (self.default_space(device), device.gpu_id)
        } else {
            match self.classes.find(device.client, handle) {
                None => return status::OBJECT_NOT_FOUND,
                Some(entry) if entry.kind != Kind::VaSpace => return status::INVALID_OBJECT_HANDLE,
                Some(entry) => match self.classes.space(device.client, handle) {
                    Some(space) => (space, entry.gpu_id),
                    None => return status::INVALID_STATE,
                },
            }
        };
        vaspace::va_caps(&space, self.mmu_format(gpu_id), params)
    }

    /// GMMU format of the chip with this GPU id.
    fn mmu_format(&self, gpu_id: u32) -> MmuFormat {
        self.gpus
            .facts(gpu_id)
            .map_or(MmuFormat::Ver2, GpuFacts::mmu_format)
    }

    /// The space a device of VA mode 0 or 1 is constructed with, on its chip's format.
    fn default_space(&self, device: &Entry) -> VaSpace {
        device_default_space(self.gpus, device)
    }

    /// The device above the parent of a new object, with the GPU id.
    fn device_above(&self, object: &ObjectRef) -> Option<Entry> {
        self.classes
            .find(object.client, object.parent)
            .and_then(|parent| self.classes.device_of(&parent))
    }

    /// Enters a constructed memory object into both tables.
    fn memory_entry_stamped(
        &mut self,
        object: &ObjectRef,
        entry: memory::Object,
        stamp: memory::VirtRootStamp,
    ) -> NvStatus {
        if let Err(status) = self.classes.memory.insert_stamped(entry, stamp) {
            return status;
        }
        let result = self.child(object, Kind::Memory);
        if result != status::OK {
            self.classes.memory.remove(object.client, object.handle);
        }
        result
    }

    fn memory_entry(&mut self, object: &ObjectRef, entry: memory::Object) -> NvStatus {
        if let Err(status) = self.classes.memory.insert(entry) {
            return status;
        }
        let result = self.child(object, Kind::Memory);
        if result != status::OK {
            self.classes.memory.remove(object.client, object.handle);
        }
        result
    }

    /// 0xc361 (`VOLTA_USERMODE_A`, `_nv059710rm`) and 0x90e6 (`GF100_SUBDEVICE_MASTER`,
    /// `_nv029257rm`): BAR0 register-window objects under a subdevice.
    fn register_window(
        &mut self,
        object: &ObjectRef,
        offset: u64,
        bytes: u64,
        write_only: bool,
        bar1: bool,
        compat_window: bool,
    ) -> NvStatus {
        let Some(device) = self
            .device_above(object)
            .or_else(|| self.classes.ancestor_device(object.client, object.parent))
        else {
            return status::INVALID_OBJECT_PARENT;
        };
        // Allow usermode / subdevice-master register windows on all real NVIDIA architectures.
        if !self
            .gpus
            .facts_mut(device.gpu_id)
            .is_some_and(|facts| facts.boot0 != 0)
        {
            return status::NOT_SUPPORTED;
        }
        if !self.classes.memory.has_room() {
            return status::INSUFFICIENT_RESOURCES;
        }
        self.memory_entry(
            object,
            memory::Object {
                client: object.client,
                handle: object.handle,
                gpu: device.gpu_id,
                size: bytes,
                backing: Backing::Register {
                    offset,
                    bytes,
                    write_only,
                    bar1,
                    compat_window,
                },
                p2p: 0,
                device_read_only: false,
                duped: false,
            },
        )
    }

    /// 0x40 (`memory::video`): frames of the GPU's physical memory allocator.
    fn video_memory(&mut self, object: &ObjectRef, params: &mut [u8]) -> NvStatus {
        let Some(device) = self.device_above(object) else {
            return status::INVALID_OBJECT_PARENT;
        };
        let (region, turing_plus) = match self.gpus.facts_mut(device.gpu_id) {
            Some(facts) if facts.boot0 != 0 => {
                (facts.video, !facts.is_gv100() && facts.arch()[0] >= 0x160)
            }
            _ => (None, false),
        };
        let Some(region) = region else {
            // No memory manager heap for this GPU (the first open has not built one).
            return status::NOT_SUPPORTED;
        };
        if !self.classes.memory.has_room() {
            return status::INSUFFICIENT_RESOURCES;
        }
        let mut reply = [0u8; memory::PARAMS];
        copy_block(&mut reply, &params[..memory::PARAMS]);
        let compr_req = (get(params, 24) >> 12) & 3;
        let gpu_id = device.gpu_id;
        let (granted, skip_vram_scrub) = match grant_client_video(
            &mut self.classes.memory,
            self.engine,
            gpu_id,
            &mut reply,
            &region,
            turing_plus,
        ) {
            Ok(memory::ScrubGrant::Clean(video)) => (video, true),
            Ok(memory::ScrubGrant::Fallback(video)) => (video, false),
            Err(st) => return st,
        };
        let mut pte_kind = granted.pte_kind;
        let scrub_res = if skip_vram_scrub {
            // Clean grant: the frames finished scrubbing before they were handed out.
            // Spec 5.2 lines 697-698. Do not write VRAM. A compressible kind still cannot
            // be handed out: physical CE memset does not clear the compression bit cache.
            match clean_grant_compr(pte_kind, compr_req) {
                ComprPolicy::Reject => Err(status::NOT_SUPPORTED),
                ComprPolicy::Downgrade => {
                    pte_kind = downgrade_compressible(&mut reply);
                    Ok(())
                }
                ComprPolicy::Keep => Ok(()),
            }
        } else {
            let engine = &mut *self.engine;
            let channels = &self.classes.channels;
            let memory = &self.classes.memory;
            let mut scrub_res =
                channel::zero_granted_video(memory, engine, channels, gpu_id, &granted, pte_kind);
            // Optional compression (`COMPR_ANY` / `DISABLE_PLC_ANY`, i.e. `compr_req != 1`):
            // when the engine cannot perform compression-aware scrubbing (`NOT_SUPPORTED`),
            // fall back to the matching uncompressed Turing+ kind, clear the granted compression
            // and ZBC flags in `reply`, and scrub with the uncompressed kind.
            // `COMPR_REQUIRED` (`compr_req == 1`) continues to fail closed.
            if scrub_res == Err(status::NOT_SUPPORTED)
                && matches!(
                    clean_grant_compr(pte_kind, compr_req),
                    ComprPolicy::Downgrade
                )
            {
                pte_kind = downgrade_compressible(&mut reply);
                scrub_res = channel::zero_granted_video(
                    memory, engine, channels, gpu_id, &granted, pte_kind,
                );
            }
            scrub_res
        };
        if let Err(scrub_status) = scrub_res {
            self.classes.memory.free_scatter_id(granted.scatter_id);
            return scrub_status;
        }
        // On Turing+ (GSP-RM) GPUs, select exact uncompressed VRAM PTE kind matching
        // 580.196.07 `memmgrChooseKind_TU102` (0x23d030) / `memmgrChooseKindZ_TU102` (0x23cf50):
        // depth/stencil (`kind` 1 | 16) uses the Z-kind table; all non-depth VRAM uses `0x06`
        // (`NV_MMU_PTE_KIND_GENERIC_MEMORY`, even when `attr` does not set block-linear).
        if (pte_kind == 0 || pte_kind == 0xfe)
            && self
                .gpus
                .facts_mut(device.gpu_id)
                .is_some_and(|f| f.uses_gsp_rm())
        {
            let alloc_kind = get(&reply, 4);
            let out_attr = get(&reply, 24);
            pte_kind = choose_turing_vram_kind(alloc_kind, out_attr);
            reply[32..36].copy_from_slice(&u32::from(pte_kind).to_le_bytes());
        }
        let rc = self.memory_entry(
            object,
            memory::Object {
                client: object.client,
                handle: object.handle,
                gpu: device.gpu_id,
                size: granted.size,
                backing: Backing::Video {
                    offset: granted.offset,
                    bytes: granted.size,
                    page: granted.page,
                    pte_kind,
                    scatter_id: granted.scatter_id,
                },
                p2p: 0,
                device_read_only: get(params, 28) & memory::ATTR2_PROTECTION_DEVICE_READ_ONLY != 0,
                duped: false,
            },
        );
        if rc == status::OK {
            copy_block(&mut params[..memory::PARAMS], &reply);
        } else {
            self.classes.memory.free_scatter_id(granted.scatter_id);
        }
        rc
    }

    /// 0x3e (`memory::system`): pages of the operating system.
    fn system_memory(&mut self, object: &ObjectRef, params: &mut [u8]) -> NvStatus {
        let Some(device) = self.device_above(object) else {
            return status::INVALID_OBJECT_PARENT;
        };
        if !self.classes.memory.has_room() {
            return status::INSUFFICIENT_RESOURCES;
        }
        let turing_plus = self
            .gpus
            .facts_mut(device.gpu_id)
            .is_some_and(|f| !f.is_gv100() && f.arch()[0] >= 0x160);
        let mut reply = [0u8; memory::PARAMS];
        copy_block(&mut reply, &params[..memory::PARAMS]);
        let request = match memory::system_for_arch(&mut reply, turing_plus) {
            Ok(request) => request,
            Err(status) => return status,
        };
        let count = request.size / 0x1000;
        let pages = match self.os.alloc_pages(
            device.gpu_id,
            count,
            request.page,
            request.contiguous,
            request.cache,
            request.node,
        ) {
            Ok(pages) => pages,
            Err(status) => return status,
        };
        if let Some(refused) = request.refused {
            let allow_niso_display = refused == status::INVALID_STATE
                && self.gpus.facts_mut(device.gpu_id).is_some_and(|f| {
                    (!f.is_gv100() && f.display_fuse.is_none_or(|fuse| fuse.display_present()))
                        || (f.is_gv100()
                            && f.display_fuse.is_some_and(|fuse| fuse.display_present()))
                });
            let final_refusal = if !allow_niso_display {
                Some(refused)
            } else if request.smmu_refused {
                Some(status::NOT_SUPPORTED)
            } else {
                None
            };
            if let Some(err) = final_refusal {
                self.os.free_pages(
                    device.gpu_id,
                    pages,
                    count,
                    request.contiguous,
                    request.cache,
                );
                return err;
            }
        }
        if request.kernel_mapping {
            if let Err(status) = self.os.kernel_map(device.gpu_id, pages, request.size) {
                self.os.free_pages(
                    device.gpu_id,
                    pages,
                    count,
                    request.contiguous,
                    request.cache,
                );
                return status;
            }
        }
        copy_block(&mut params[..memory::PARAMS], &reply);
        let result = self.memory_entry(
            object,
            memory::Object {
                client: object.client,
                handle: object.handle,
                gpu: device.gpu_id,
                size: request.size,
                backing: Backing::System {
                    pages,
                    contiguous: request.contiguous,
                    cache: request.cache,
                    gpu_cacheable: request.gpu_cacheable,
                    kernel_mapped: request.kernel_mapping,
                    shared: false,
                    pte_kind: get(&reply, 32) as u8,
                },
                p2p: 0,
                device_read_only: get(params, 28) & memory::ATTR2_PROTECTION_DEVICE_READ_ONLY != 0,
                duped: false,
            },
        );
        // No table entry owns the pages after a failed insert.
        if result != status::OK {
            if request.kernel_mapping {
                self.os.kernel_unmap(device.gpu_id, pages);
            }
            self.os.free_pages(
                device.gpu_id,
                pages,
                count,
                request.contiguous,
                request.cache,
            );
        }
        result
    }

    /// `0xde` on a GPU with an RUSD buffer (`gpushareddataConstruct_IMPL`): a system-memory object of
    /// `sizeof(NV00DE_SHARED_DATA)` bytes on the GPU's one buffer, which it never releases. `None` for a GPU without
    /// a buffer. The allocation's `polledDataMask` is the kernel side's to send (`rusd::Table::alloc_poll`). A shadow
    /// buffer (GSP-RM 580) is mapped as its 620-layout page, for R620 userspace only; other callers get `None`.
    fn shared_data(&mut self, object: &ObjectRef) -> Option<NvStatus> {
        let device = self.device_above(object)?;
        let buffer = self.classes.rusd.buffer(device.gpu_id)?;
        if buffer.shadow && !self.classes.rusd.r620_caller {
            return None;
        }
        if !self.classes.memory.has_room() {
            return Some(status::INSUFFICIENT_RESOURCES);
        }
        let st = self
            .classes
            .rusd
            .add_object(device.gpu_id, object.client, object.handle);
        if st != status::OK {
            return Some(st);
        }
        let st = self.memory_entry(
            object,
            memory::Object {
                client: object.client,
                handle: object.handle,
                gpu: device.gpu_id,
                size: rusd::object_bytes(buffer.shadow),
                backing: Backing::System {
                    pages: buffer.pages,
                    contiguous: true,
                    cache: 0, // NV_MEMORY_CACHED
                    gpu_cacheable: false,
                    kernel_mapped: false,
                    shared: false,
                    pte_kind: 0,
                },
                p2p: 0,
                device_read_only: false,
                duped: false,
            },
        );
        if st != status::OK {
            self.classes
                .rusd
                .remove_object(object.client, object.handle);
        }
        Some(st)
    }

    /// 0x50a0 (`memory::virtual_memory`): a range of an RM-managed address space.
    fn virtual_memory(&mut self, object: &ObjectRef, params: &mut [u8]) -> NvStatus {
        let Some(device) = self.device_above(object) else {
            return status::INVALID_OBJECT_PARENT;
        };
        if let Err(status) = memory::virtual_prologue(params) {
            return status;
        }
        // vaspaceGetByHandleOrDeviceDefault.
        let handle = get(params, 108);
        let space = if handle == 0 {
            if device.va_mode == 2 {
                return status::INVALID_STATE;
            }
            self.default_space(&device)
        } else {
            match self.classes.find(object.client, handle) {
                None => return status::OBJECT_NOT_FOUND,
                Some(entry) if entry.kind != Kind::VaSpace => return status::INVALID_OBJECT_HANDLE,
                Some(_) => match self.classes.space(object.client, handle) {
                    Some(space) => space,
                    None => return status::INVALID_STATE,
                },
            }
        };
        if !self.classes.memory.has_room() {
            return status::INSUFFICIENT_RESOURCES;
        }
        // Reserve `[0x0000_00f0_0000_0000, 0x0000_00ff_ffff_ffff]` (`KERNEL_CTX_VA_START..=END`,
        // matching `ga10x_objects.rs` and `gsp_route.rs`) inside the 40-bit GR VA range on
        // kernel-managed GSP-RM VA spaces for per-TSG and global GR context buffers. Allow only
        // the explicit fixed unmapped guard-page reservation at `0x0000_00ff_ffff_0000`
        // (`<= 64 KiB`) that `libnvidia-eglcore.so` places at the top of the 40-bit VA space.
        const KERNEL_CTX_VA_START: u64 = 0x0000_00f0_0000_0000;
        const KERNEL_CTX_VA_END: u64 = 0x0000_00ff_ffff_ffff;
        const GUARD_PAGE_VA: u64 = 0x0000_00ff_ffff_0000;
        const GUARD_PAGE_MAX_SIZE: u64 = 0x1_0000;
        let req_flags = get(params, 8);
        let req_size = quad(params, 64);
        let req_offset = quad(params, 80);
        let is_guard_page_reservation = (req_flags & memory::FLAG_FIXED) != 0
            && (req_flags & memory::FLAG_SPARSE) == 0
            && req_offset == GUARD_PAGE_VA
            && req_size != 0
            && req_size <= GUARD_PAGE_MAX_SIZE;
        let is_gsp_rm = self
            .gpus
            .facts_mut(device.gpu_id)
            .is_some_and(|f| f.uses_gsp_rm() || f.is_gsp_rm());
        if is_gsp_rm
            && !space.externally_owned
            && !is_guard_page_reservation
            && space.start >= KERNEL_CTX_VA_START
            && space.limit <= KERNEL_CTX_VA_END
        {
            return status::NO_MEMORY;
        }
        let heap = memory::Heap {
            start: space.start,
            limit: space.limit,
            externally_owned: space.externally_owned,
        };
        let reserves = memory::virtual_reserves(params);
        let mut reply = [0u8; memory::PARAMS];
        copy_block(&mut reply, &params[..memory::PARAMS]);
        let turing_plus = self
            .gpus
            .facts_mut(device.gpu_id)
            .is_some_and(|f| !f.is_gv100() && f.arch()[0] >= 0x160);
        let gsp_reserved = if is_gsp_rm {
            Some(memory::Extent {
                base: 0x1_0000_0000,
                last: 0x1_1fff_ffff,
            })
        } else {
            None
        };
        let kernel_ctx_reserved = if is_gsp_rm && !space.externally_owned {
            Some(memory::Extent {
                base: KERNEL_CTX_VA_START,
                last: if is_guard_page_reservation {
                    GUARD_PAGE_VA - 1
                } else {
                    KERNEL_CTX_VA_END
                },
            })
        } else {
            None
        };
        let target_space_pdb =
            self.classes
                .resolve_space_pdb(object.client, handle, device.handle, 0);
        let (target_explicit_new, target_space_id) = if handle != 0 {
            self.classes
                .find_space_entry(object.client, handle)
                .map_or((false, 0), |e| {
                    (matches!(e.space, Constructed::New(_)), e.space_id)
                })
        } else {
            (false, device.default_space_id)
        };
        let target_hw_space = if target_explicit_new && target_space_pdb == 0 {
            None
        } else {
            Some((device.gpu_id, target_space_pdb, target_space_id))
        };
        self.classes
            .flush_unstamped_virtual_roots(Some((object.client, device)));
        let range = if self.classes.memory.can_use_virt_root_index() {
            match self.classes.virtual_alloc_indexed(
                &mut reply,
                &heap,
                gsp_reserved,
                kernel_ctx_reserved,
                turing_plus,
                device.gpu_id,
                target_explicit_new,
                target_space_pdb,
                target_space_id,
                target_hw_space.is_some(),
            ) {
                Ok(range) => range,
                Err(status) => return status,
            }
        } else {
            match self.classes.virtual_alloc_fallback(
                object.client,
                device,
                &mut reply,
                &heap,
                gsp_reserved,
                kernel_ctx_reserved,
                turing_plus,
                target_explicit_new,
                target_space_pdb,
                target_space_id,
                target_hw_space,
            ) {
                Ok(range) => range,
                Err(status) => return status,
            }
        };
        let target_stamp = memory::VirtRootStamp::resolved(
            device.gpu_id,
            target_explicit_new,
            target_space_pdb,
            target_space_id,
        );
        let mut virt_kind = get(&reply, 32) as u8;
        let virt_page = match (get(&reply, 24) >> 23) & 3 {
            1 => memory::PAGE_4K,
            2 => memory::PAGE_64K,
            3 => memory::PAGE_2M,
            _ => memory::PAGE_4K,
        };
        if let (true, Some(range)) = (reserves, range) {
            let size = range.last - range.base + 1;
            if self.os.reserve_page_tables(device.gpu_id, range.base, size) != status::OK {
                // The original does not give the range back to the address heap: it is
                // lost until the address space goes.
                let _ = self.classes.memory.insert_stamped(
                    memory::Object {
                        client: object.client,
                        handle: 0,
                        gpu: device.gpu_id,
                        size,
                        backing: Backing::Virtual {
                            space: handle,
                            range: Some(range),
                            pte_kind: virt_kind,
                            page_size: virt_page,
                            sparse: false,
                        },
                        p2p: 0,
                        device_read_only: false,
                        duped: false,
                    },
                    target_stamp,
                );
                return status::INSUFFICIENT_RESOURCES;
            }
        }
        // On Turing+ (GSP-RM) GPUs, record the virtual surface's PTE kind (`memmgrChooseKind_TU102`)
        // so Vulkan `NV_ESC_RM_MAP_MEMORY_DMA` with `flags & 0x8` (`virtmemMapTo_IMPL` 0x300210)
        // programs the image's depth/generic kind instead of the backing slab's kind.
        if (virt_kind == 0 || virt_kind == 0xfe)
            && self
                .gpus
                .facts_mut(device.gpu_id)
                .is_some_and(|f| f.uses_gsp_rm())
        {
            let alloc_kind = get(&reply, 4);
            let out_attr = get(&reply, 24);
            virt_kind = choose_turing_vram_kind(alloc_kind, out_attr);
            reply[32..36].copy_from_slice(&u32::from(virt_kind).to_le_bytes());
        }
        let sparse = (get(&reply, 8) & memory::FLAG_SPARSE) != 0;
        copy_block(&mut params[..memory::PARAMS], &reply);
        self.memory_entry_stamped(
            object,
            memory::Object {
                client: object.client,
                handle: object.handle,
                gpu: device.gpu_id,
                size: quad(params, 64),
                backing: Backing::Virtual {
                    space: handle,
                    range,
                    pte_kind: virt_kind,
                    page_size: virt_page,
                    sparse,
                },
                p2p: 0,
                device_read_only: false,
                duped: false,
            },
            target_stamp,
        )
    }

    /// 0x71 as `NV_ESC_RM_ALLOC_MEMORY` builds it: a pinned page array (descriptor type 1)
    /// whose token is the descriptor. Any other request for the class is not established.
    fn os_descriptor_memory(
        &mut self,
        object: &ObjectRef,
        params: &mut [u8],
        scope: &Scope,
    ) -> NvStatus {
        let Some(device) = self.device_above(object) else {
            return status::INVALID_OBJECT_PARENT;
        };
        if !scope.caller.pinned || get(params, 32) != 1 {
            return status::NOT_SUPPORTED;
        }
        let (attr, attr2) = (get(params, 8), get(params, 12));
        let (lock, limit) = (quad(params, 16), quad(params, 24));
        // osCreateMemFromOsDescriptor, then osCreateOsDescriptorFromPageArray.
        if limit == 0 {
            return status::INVALID_PARAM_STRUCT;
        }
        if !matches!(attr >> 29, 1 | 5) || attr >> 27 & 3 == 2 {
            return status::INVALID_FLAGS;
        }
        if !self.classes.memory.has_room() {
            return status::INSUFFICIENT_RESOURCES;
        }
        let count = 1 + limit / 0x1000;
        let pages =
            match self
                .os
                .register_user_pages(device.gpu_id, lock, count, attr2 >> 25 & 3 == 2)
            {
                Ok(pages) => pages,
                Err(status) => return status,
            };
        let result = self.memory_entry(
            object,
            memory::Object {
                client: object.client,
                handle: object.handle,
                gpu: device.gpu_id,
                size: count * 0x1000,
                backing: Backing::UserPages {
                    lock,
                    pages,
                    writable: attr2 & 0x40_0000 == 0,
                },
                p2p: 0,
                device_read_only: attr2 & memory::ATTR2_PROTECTION_DEVICE_READ_ONLY != 0,
                duped: false,
            },
        );
        if result != status::OK {
            self.os.unregister_user_pages(device.gpu_id, pages, count);
        }
        result
    }

    /// 0xd01 `NV0000_CTRL_CMD_CLIENT_GET_ADDR_SPACE_TYPE` (`_nv019591rm`): the address
    /// space behind an object of the client. Register windows (0xc361, 0x90e6) have no
    /// class here yet.
    fn address_space_type(&self, client: u32, params: &mut [u8]) -> NvStatus {
        let handle = get(params, 0);
        if handle == client {
            return status::INVALID_OBJECT;
        }
        let Some(entry) = self.classes.find(client, handle) else {
            return status::OBJECT_NOT_FOUND;
        };
        let kind = match entry.kind {
            Kind::Memory => match self
                .classes
                .memory
                .find(client, handle)
                .map(|object| object.backing)
            {
                Some(Backing::Video { .. }) => memory::ADDR_SPACE_FBMEM,
                Some(Backing::Register { .. }) => memory::ADDR_SPACE_REGMEM,
                Some(Backing::System { .. } | Backing::UserPages { .. }) => {
                    memory::ADDR_SPACE_SYSMEM
                }
                Some(Backing::Virtual { .. } | Backing::QuarantinedVirtual { .. }) => {
                    return status::INVALID_ARGUMENT;
                }
                None => return status::INVALID_STATE,
            },
            Kind::Channel => {
                let Some((gpu, _, aperture)) = self.classes.channels.channel_userd(client, handle)
                else {
                    return status::INVALID_STATE;
                };
                if aperture != Aperture::Video
                    || !self
                        .gpus
                        .facts(gpu)
                        .is_some_and(|facts| matches!(facts.arch()[0], 0x110 | 0x120 | 0x130))
                {
                    return status::NOT_SUPPORTED;
                }
                // A framebuffer-backed Maxwell/Pascal channel maps its USERD through BAR1.
                memory::ADDR_SPACE_FBMEM
            }
            // An object without a GPU behind it.
            Kind::ConfidentialCompute | Kind::MpsCompute | Kind::SmcSession => {
                return status::INVALID_OBJECT;
            }
            _ => return status::NOT_SUPPORTED,
        };
        put(params, 8, kind);
        status::OK
    }

    /// 0x503c0104 and 0x503c0105 on a ThirdPartyP2P object: the registration of a video
    /// memory object. Only the workload's form is established: a video memory object of
    /// the client, registered once, then unregistered.
    fn p2p_video_memory(
        &mut self,
        object: &ObjectRef,
        register: bool,
        params: &mut [u8],
    ) -> NvStatus {
        let handle = get(params, 0);
        let Some(entry) = self.classes.memory.find_mut(object.client, handle) else {
            return if register {
                status::NOT_SUPPORTED
            } else {
                status::OBJECT_NOT_FOUND
            };
        };
        if !matches!(entry.backing, Backing::Video { .. }) {
            return status::NOT_SUPPORTED;
        }
        if register {
            if entry.p2p != 0
                || quad(params, 24)
                    .checked_add(quad(params, 16))
                    .is_none_or(|end| end > entry.size)
            {
                return status::NOT_SUPPORTED;
            }
            entry.p2p = object.handle;
            status::OK
        } else if entry.p2p == object.handle {
            entry.p2p = 0;
            status::OK
        } else {
            status::OBJECT_NOT_FOUND
        }
    }

    /// The device above the parent of a channel-class object, when its GPU is one the
    /// channel rules were established for.
    fn channel_device(&mut self, object: &ObjectRef) -> Result<Entry, NvStatus> {
        // deviceGetByHandle of the constructors.
        let Some(device) = self.classes.ancestor_device(object.client, object.parent) else {
            return Err(status::INVALID_ARGUMENT);
        };
        if !self
            .gpus
            .facts_mut(device.gpu_id)
            .is_some_and(|facts| facts.boot0 != 0)
        {
            return Err(status::NOT_SUPPORTED);
        }
        Ok(device)
    }

    /// 0xa06c under a device (`channel::Table::group_alloc`).
    fn channel_group(&mut self, object: &ObjectRef, params: &[u8], scope: &Scope) -> NvStatus {
        let device = match self.channel_device(object) {
            Ok(device) => device,
            Err(status) => return status,
        };
        let classes = &mut *self.classes;
        let view = View {
            entries: &classes.entries,
            spaces: &classes.spaces,
            memory: &classes.memory,
            gpus: &*self.gpus,
            device: Some(device),
        };
        let result = classes.channels.group_alloc(
            &mut *self.engine,
            &view,
            &channel::GroupRequest {
                client: object.client,
                handle: object.handle,
                gpu: device.gpu_id,
                va_mode: device.va_mode,
                params,
                internal: scope.internal,
            },
        );
        if result != status::OK {
            return result;
        }
        let result = self.child(object, Kind::ChannelGroup);
        if result != status::OK {
            self.classes
                .channels
                .group_free(&mut *self.engine, object.client, object.handle);
        }
        result
    }

    /// 0x9067 under a group (`channel::Table::share_alloc`).
    fn context_share(&mut self, object: &ObjectRef, params: &mut [u8]) -> NvStatus {
        let device = match self.channel_device(object) {
            Ok(device) => device,
            Err(status) => return status,
        };
        let classes = &mut *self.classes;
        let view = View {
            entries: &classes.entries,
            spaces: &classes.spaces,
            memory: &classes.memory,
            gpus: &*self.gpus,
            device: Some(device),
        };
        let result = classes.channels.share_alloc(
            &mut *self.engine,
            &view,
            &mut channel::ShareRequest {
                client: object.client,
                handle: object.handle,
                parent: object.parent,
                params,
            },
        );
        if result != status::OK {
            return result;
        }
        let result = self.child(object, Kind::ContextShare);
        if result != status::OK {
            self.classes
                .channels
                .share_free(object.client, object.handle);
        }
        result
    }

    /// 0xc36f under a group or a device (`channel::Table::channel_alloc`).
    fn gpfifo_channel(&mut self, object: &ObjectRef, params: &mut [u8], scope: &Scope) -> NvStatus {
        let device = match self.channel_device(object) {
            Ok(device) => device,
            Err(status) => return status,
        };
        let allow_sysmem_userd = self
            .gpus
            .facts_mut(device.gpu_id)
            .is_some_and(|facts| facts.is_gv11b());
        let parent_is_group = self
            .classes
            .find(object.client, object.parent)
            .is_some_and(|parent| parent.kind == Kind::ChannelGroup);
        let classes = &mut *self.classes;
        let view = View {
            entries: &classes.entries,
            spaces: &classes.spaces,
            memory: &classes.memory,
            gpus: &*self.gpus,
            device: Some(device),
        };
        let owner = (scope.isolation_of)(object.client).unwrap_or(scope.caller.owner);
        let result = classes.channels.channel_alloc(
            &mut *self.engine,
            &mut *self.os,
            &view,
            scope.isolation_of,
            &mut channel::ChannelRequest {
                class: object.class,
                client: object.client,
                handle: object.handle,
                parent: object.parent,
                parent_is_group,
                va_mode: device.va_mode,
                gpu: device.gpu_id,
                admin: scope.caller.admin,
                allow_sysmem_userd,
                owner: channel::IsolationId(owner),
                userd_owner: channel::UserdFileOwner(scope.caller.owner),
                params,
                internal: scope.internal,
            },
        );
        classes
            .channels
            .drain_retired_userds(&mut classes.memory, self.os);
        if result != status::OK {
            return result;
        }
        let result = self.child(object, Kind::Channel);
        if result != status::OK {
            self.classes.channels.channel_free_with_memory(
                &mut *self.engine,
                &mut self.classes.memory,
                self.os,
                object.client,
                object.handle,
            );
        }
        result
    }

    /// 0x275 `NV0000_CTRL_CMD_GPU_GET_UUID_FROM_GPU_ID` (`_nv019638rm` -> `_nv030562rm`, 268 B).
    #[inline(never)]
    fn gpu_uuid_from_gpu_id(&mut self, params: &mut [u8]) -> NvStatus {
        if params.len() < 268 {
            return status::INVALID_PARAM_STRUCT;
        }
        let gpu_id = get(params, 0);
        let flags = get(params, 4);
        if (flags & 4) != 0 {
            return status::INVALID_FLAGS;
        }
        let Some(gpu) = self.gpus.facts_mut(gpu_id) else {
            return status::OBJECT_NOT_FOUND;
        };
        let uuid = if gpu.uuid != [0u8; 16] {
            gpu.uuid
        } else {
            let mut fallback = [0u8; 16];
            let w0 = gpu.pci_device_id ^ 0x5631_3030;
            let w1 = gpu.pci_subsystem_id ^ gpu.boot0;
            let w2 = gpu_id ^ 0x4e56_5253;
            let w3 = gpu.boot0.rotate_left(13) ^ gpu_id.rotate_right(5);
            fallback[0..4].copy_from_slice(&w0.to_le_bytes());
            fallback[4..8].copy_from_slice(&w1.to_le_bytes());
            fallback[8..12].copy_from_slice(&w2.to_le_bytes());
            fallback[12..16].copy_from_slice(&w3.to_le_bytes());
            fallback
        };
        for byte in &mut params[8..264] {
            *byte = core::hint::black_box(0);
        }
        if (flags & 3) == 2 {
            for (i, &b) in uuid.iter().enumerate() {
                params[8 + i] = b;
            }
            put(params, 0x108, 16);
        } else {
            const HEX: &[u8; 16] = b"0123456789abcdef";
            let prefix = b"GPU-";
            let mut pos = 8usize;
            for &b in prefix {
                params[pos] = b;
                pos += 1;
            }
            for (i, &b) in uuid.iter().enumerate() {
                if matches!(i, 4 | 6 | 8 | 10) {
                    params[pos] = b'-';
                    pos += 1;
                }
                params[pos] = HEX[(b >> 4) as usize];
                params[pos + 1] = HEX[(b & 0xf) as usize];
                pos += 2;
            }
            params[pos] = 0;
            put(params, 0x108, (pos - 8 + 1) as u32);
        }
        status::OK
    }

    /// 0xc3c0 and 0xc3b5 under a channel (`channel::Table::object_alloc`).
    // Out of line: inlining the class lookup here pushes `construct` past 1024 bytes of stack.
    #[inline(never)]
    fn engine_object(&mut self, object: &ObjectRef, params: &[u8]) -> NvStatus {
        let device = match self.channel_device(object) {
            Ok(device) => device,
            Err(status) => return status,
        };
        // The class database of the GPU says which engines still own the class.
        let Some((arch, stage)) = self
            .gpus
            .facts_mut(device.gpu_id)
            .and_then(|facts| facts.class_stage().map(|s| (facts.arch(), s)))
        else {
            return status::NOT_SUPPORTED;
        };
        let class_on = |class: u32, descriptor: u32| {
            class_db::records_for_arch(arch, stage).any(|record| record == (class, descriptor))
        };
        let classes = &mut *self.classes;
        let view = View {
            entries: &classes.entries,
            spaces: &classes.spaces,
            memory: &classes.memory,
            gpus: &*self.gpus,
            device: Some(device),
        };
        let result = classes.channels.object_alloc(
            &mut *self.engine,
            &view,
            &channel::ObjectRequest {
                client: object.client,
                handle: object.handle,
                parent: object.parent,
                class: object.class,
                params,
                class_on: &class_on,
            },
        );
        if result != status::OK {
            return result;
        }
        let result = self.child(object, Kind::EngineObject);
        if result != status::OK {
            let classes = &mut *self.classes;
            let view = View {
                entries: &classes.entries,
                spaces: &classes.spaces,
                memory: &classes.memory,
                gpus: &*self.gpus,
                device: Some(device),
            };
            classes
                .channels
                .object_free(&mut *self.engine, &view, object.client, object.handle);
        }
        result
    }

    /// 0x79 (and 0x05 after the fixup) under any object (`event::Table::construct`).
    fn event(
        &mut self,
        object: &ObjectRef,
        class: u32,
        kernel: bool,
        params: &mut [u8],
    ) -> NvStatus {
        let kernel_cb_ex = if kernel
            && class == event::CLASS_KERNEL_CALLBACK_EX
            && params.len() >= event::PARAMS
        {
            let ptr = u64::from_le_bytes(params[16..24].try_into().unwrap());
            self.os.read_kernel_callback_ex(ptr)
        } else {
            None
        };
        let classes = &mut *self.classes;
        let entries = &classes.entries;
        let client = object.client;
        // Objects that implement INotifier (Subdevice, Channel, EngineObject, display/sync BinaryApi
        // and ContextDma).
        let source = |handle: u32| {
            let entry = entries
                .iter()
                .flatten()
                .find(|entry| entry.client == client && entry.handle == handle)?;
            let kind = match entry.kind {
                Kind::Subdevice => event::Source::Subdevice,
                Kind::Channel | Kind::EngineObject | Kind::BinaryApi | Kind::ContextDma => {
                    event::Source::Notifier
                }
                Kind::Memory if entry.is_notifier => event::Source::Notifier,
                _ => return None,
            };
            Some((kind, entry.gpu_id))
        };
        let result = classes.events.construct(
            &mut event::Request {
                client,
                handle: object.handle,
                class,
                kernel,
                kernel_cb_ex,
                params,
            },
            &source,
        );
        if result != status::OK {
            return result;
        }
        let result = self.child(object, Kind::Event);
        if result != status::OK {
            self.classes.events.release(client, object.handle, 0);
        }
        result
    }

    /// Controls of the channel classes and the two device and subdevice commands that
    /// read channel state.
    #[inline(never)]
    fn channel_control(
        &mut self,
        object: &ObjectRef,
        entry: &Entry,
        cmd: u32,
        params: &mut [u8],
    ) -> NvStatus {
        let device = self.classes.ancestor_device(object.client, object.handle);
        let classes = &mut *self.classes;
        let view = View {
            entries: &classes.entries,
            spaces: &classes.spaces,
            memory: &classes.memory,
            gpus: &*self.gpus,
            device,
        };
        let (client, handle) = (object.client, object.handle);
        let st =
            match (entry.kind, cmd) {
                (Kind::ChannelGroup, channel::CMD_SCHEDULE) => {
                    classes
                        .channels
                        .schedule(&mut *self.engine, &view, client, handle, params)
                }
                (Kind::ChannelGroup, channel::CMD_SET_TIMESLICE) => {
                    classes
                        .channels
                        .set_timeslice(&mut *self.engine, client, handle, params)
                }
                (Kind::ChannelGroup, channel::CMD_PREEMPT) => {
                    classes
                        .channels
                        .preempt(&mut *self.engine, client, handle, params)
                }
                (Kind::Channel, channel::CMD_CLASS_ENGINE_ID) => {
                    classes.channels.class_engine_id(client, handle, params)
                }
                (Kind::Channel, channel::CMD_CHANNEL_SCHEDULE) => classes
                    .channels
                    .channel_schedule(&mut *self.engine, &view, client, handle, params),
                (Kind::Channel, channel::CMD_CHANNEL_BIND) => {
                    classes
                        .channels
                        .channel_bind(&mut *self.engine, client, handle, params)
                }
                (Kind::Channel, channel::CMD_WORK_SUBMIT_TOKEN) => classes
                    .channels
                    .work_submit_token(&mut *self.engine, &mut *self.os, client, handle, params),
                (Kind::Channel, channel::CMD_SET_WORK_SUBMIT_TOKEN_NOTIF) => classes
                    .channels
                    .set_work_submit_token_notif(client, handle, params),
                (Kind::Device, channel::CMD_CHANNEL_LIST) => {
                    classes.channels.channel_list(client, params, self.nested)
                }
                (Kind::Subdevice, channel::CMD_CTX_BUFFER_SIZE) => classes
                    .channels
                    .context_buffer_size(&mut *self.engine, &view, client, params),
                (Kind::Subdevice, channel::CMD_PROMOTE_CTX) => {
                    classes
                        .channels
                        .promote_ctx(&mut *self.engine, client, params)
                }
                (Kind::Subdevice, channel::CMD_EVICT_CTX) => {
                    classes
                        .channels
                        .evict_ctx(&mut *self.engine, client, params)
                }
                _ => status::NOT_SUPPORTED,
            };
        classes
            .channels
            .drain_retired_userds(&mut classes.memory, self.os);
        st
    }

    #[inline(never)]
    fn unmap_range_for_space(
        &mut self,
        gpu_id: u32,
        space_pdb: u64,
        space_id: u64,
        va: u64,
        len: u64,
        restore_sparse: bool,
    ) -> NvStatus {
        if len == 0 {
            return status::OK;
        }
        if space_pdb != 0 {
            self.engine
                .unmap_space_checked(gpu_id, space_pdb, space_id, va, len, restore_sparse)
        } else {
            self.engine
                .unmap_default_vram_checked(gpu_id, va, len, restore_sparse)
        }
    }

    #[inline(never)]
    fn drain_pending_unmap_cleanup_at(&mut self, idx: usize) {
        let Some(rec) = self.classes.dma_maps[idx] else {
            return;
        };
        if !rec.pending_cleanup || (rec.mem_mapper_cleanup && !rec.hw_mapped) {
            return;
        }
        if rec.mem_mapper_cleanup
            && self
                .engine
                .space_retired(rec.gpu, rec.space_pdb, rec.space_id)
        {
            self.retire_pending_unmap_cleanup_at(idx, rec);
            return;
        }
        let restore_sparse = rec.dma_sparse
            && rec.client != 0
            && rec.dma != 0
            && matches!(
                self.classes
                    .memory
                    .find(rec.client, rec.dma)
                    .map(|m| m.backing),
                Some(Backing::Virtual { sparse: true, .. })
            );
        let can_release = if !self.engine.has_engine() && !rec.hw_mapped {
            true
        } else {
            let st = self.unmap_range_for_space(
                rec.gpu,
                rec.space_pdb,
                rec.space_id,
                rec.va,
                rec.size,
                restore_sparse,
            );
            st == status::OK
                || (!rec.mem_mapper_cleanup
                    && self.engine.has_engine()
                    && !self
                        .engine
                        .space_active(rec.gpu, rec.space_pdb, rec.space_id))
        };
        if can_release {
            self.retire_pending_unmap_cleanup_at(idx, rec);
        }
    }

    fn retire_pending_unmap_cleanup_at(&mut self, idx: usize, rec: DmaMapRecord) {
        let _ = self.classes.dma_map_clear(idx);
        if let Some(backing) = rec.phys_backing {
            self.classes.unpin_and_release_backing(
                self.os,
                self.engine,
                rec.phys_gpu,
                rec.phys_size,
                backing,
            );
        }
    }

    #[inline(never)]
    pub(super) fn recover_mem_mapper_map_pins(&mut self, gpu: u32, hardware_quiesced: bool) {
        if self.classes.dma_maps_live == 0 {
            return;
        }
        for idx in 0..self.classes.dma_maps.len() {
            let Some(rec) = self.classes.dma_maps[idx] else {
                continue;
            };
            if rec.gpu == gpu && rec.mem_mapper_cleanup && rec.hw_mapped {
                if hardware_quiesced {
                    self.retire_pending_unmap_cleanup_at(idx, rec);
                } else {
                    self.drain_pending_unmap_cleanup_at(idx);
                }
            }
        }
    }

    #[inline(never)]
    pub fn drain_pending_unmap_cleanups(&mut self) {
        if self.classes.dma_maps_pending == 0 {
            return;
        }
        let dtotal = self.classes.dma_maps.len();
        for idx in 0..dtotal {
            self.drain_pending_unmap_cleanup_at(idx);
        }
    }

    /// Retries any `pending_cleanup` DMA records overlapping `[va, va + size)` in the same space
    /// before rejecting a fixed-VA map reuse; retains the record and backing pin if cleanup still
    /// cannot be confirmed.
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    pub fn drain_overlapping_pending_unmap_cleanups(
        &mut self,
        client: u32,
        dma: u32,
        gpu: u32,
        space_pdb: u64,
        space_id: u64,
        va: u64,
        size: u64,
    ) {
        if self.classes.dma_maps_pending == 0 {
            return;
        }
        let Some(end) = va.checked_add(size) else {
            return;
        };
        let dtotal = self.classes.dma_maps.len();
        for idx in 0..dtotal {
            let Some(rec) = self.classes.dma_maps[idx] else {
                continue;
            };
            if !rec.pending_cleanup || rec.size == 0 {
                continue;
            }
            let same_space = dma_record_matches_space(&rec, gpu, space_pdb, space_id)
                || (rec.client != 0 && rec.client == client && rec.dma == dma);
            if !same_space {
                continue;
            }
            let rec_end = rec.va.saturating_add(rec.size);
            if rec.va < end && rec_end > va {
                self.drain_pending_unmap_cleanup_at(idx);
            }
        }
    }

    #[inline(never)]
    fn user_shared_data_poll_union(&self, gpu_id: u32) -> u64 {
        let mut union = 0u64;
        for entry in self.classes.user_shared_data_polls.iter().flatten() {
            if entry.gpu_id == gpu_id {
                union |= entry.polled_data_mask;
            }
        }
        union
    }

    #[inline(never)]
    fn has_rusd_poll_pending(&self, gpu_id: u32) -> bool {
        self.gpus.rusd_poll_dirty(gpu_id)
    }

    #[inline(never)]
    fn set_rusd_poll_pending(&mut self, gpu_id: u32) {
        self.gpus.set_rusd_poll_dirty(gpu_id, true);
    }

    #[inline(never)]
    fn clear_rusd_poll_pending(&mut self, gpu_id: u32) {
        self.gpus.set_rusd_poll_dirty(gpu_id, false);
    }

    #[inline(never)]
    fn remove_user_shared_data_poll(&mut self, client: u32, handle: u32) -> Option<(u32, u64)> {
        if self.classes.user_shared_data_polls_live == 0 {
            return None;
        }
        for idx in 0..self.classes.user_shared_data_polls.len() {
            if let Some(entry) = self.classes.user_shared_data_polls[idx] {
                if entry.client == client && entry.handle == handle {
                    if self
                        .classes
                        .user_shared_data_polls
                        .clear_slot(idx)
                        .is_some()
                    {
                        self.classes.user_shared_data_polls_live =
                            self.classes.user_shared_data_polls_live.saturating_sub(1);
                    }
                    return Some((entry.gpu_id, entry.polled_data_mask));
                }
            }
        }
        None
    }

    #[inline(never)]
    fn handle_user_shared_data_poll(
        &mut self,
        client: u32,
        handle: u32,
        gpu_id: u32,
        requested_mask: u64,
    ) -> NvStatus {
        let Some(prev_mask) = self
            .classes
            .user_shared_data_polls
            .iter_mut()
            .flatten()
            .find(|e| e.client == client && e.handle == handle)
            .map(|e| {
                let prev = e.polled_data_mask;
                e.polled_data_mask = requested_mask;
                prev
            })
        else {
            return status::OBJECT_NOT_FOUND;
        };
        let pending = self.has_rusd_poll_pending(gpu_id);
        if prev_mask == requested_mask && !pending {
            return status::OK;
        }
        let union_mask = self.user_shared_data_poll_union(gpu_id);
        let st = self
            .engine
            .request_user_shared_data_poll(gpu_id, union_mask);
        if st == status::OK {
            self.clear_rusd_poll_pending(gpu_id);
        } else {
            if let Some(e) = self
                .classes
                .user_shared_data_polls
                .iter_mut()
                .flatten()
                .find(|e| e.client == client && e.handle == handle)
            {
                e.polled_data_mask = prev_mask;
            }
            self.set_rusd_poll_pending(gpu_id);
        }
        st
    }

    fn child(&mut self, object: &ObjectRef, kind: Kind) -> NvStatus {
        let gpu_id = self
            .classes
            .find(object.client, object.parent)
            .map_or(0, |parent| parent.gpu_id);
        self.classes.insert(Entry {
            client: object.client,
            handle: object.handle,
            parent: object.parent,
            kind,
            gpu_id,
            instance: if matches!(kind, Kind::BinaryApi | Kind::SmcSession) {
                object.class
            } else {
                0
            },
            cache_instance: None,
            watchdog: Requests::default(),
            resource_locks: [0; 3],
            va_mode: 0,
            va_plain: false,
            default_va_geometry: false,
            dma_offset: 0,
            dma_limit: 0,
            default_pdb: None,
            default_space_id: 0,
            ctxdma_flags: 0,
            ctxdma_offset: 0,
            ctxdma_limit: 0,
            is_notifier: false,
        })
    }

    /// `migconfigsessionConstruct_IMPL` (`0xc639`) and `migmonitorsessionConstruct_IMPL`
    /// (`0xc640`) (`mig_config_session.c:45-86`, `mig_monitor_session.c:45-86`, `os.c:4992-5073`).
    #[inline(never)]
    fn construct_smc_session(
        &mut self,
        object: &ObjectRef,
        params: &[u8],
        scope: &Scope,
    ) -> NvStatus {
        let minor = match object.class {
            CLASS_AMPERE_SMC_CONFIG_SESSION => memory::CAP_MINOR_MIG_CONFIG,
            CLASS_AMPERE_SMC_MONITOR_SESSION => memory::CAP_MINOR_MIG_MONITOR,
            _ => return status::INVALID_CLASS,
        };
        if params.len() < 8 {
            return status::INVALID_ARGUMENT;
        }
        // `NVC639_ALLOCATION_PARAMETERS` / `NVC640_ALLOCATION_PARAMETERS` (`clc639.h:38-47`,
        // `clc640.h:38-47`): `{ NvU64 capDescriptor; }`, truncated to `int fd` in `os.c:5001`.
        let fd = quad(params, 0) as i32;
        let token = match self.os.acquire_cap(minor, fd) {
            Ok(token) => token,
            Err(st) if st == status::NOT_SUPPORTED => {
                // On platforms without `nvidia-caps` (`pSys->pOsRmCaps == NULL`), stock falls
                // back to `rmclientIsAdmin` (`mig_config_session.c:71-78`).
                if !scope.caller.admin && !scope.caller.is_kernel() {
                    return status::INSUFFICIENT_PERMISSIONS;
                }
                0
            }
            Err(st) => return st,
        };
        let Some(cap_slot) = self.classes.cap_sessions.ensure_slot() else {
            if token != 0 {
                self.os.release_cap(token);
            }
            return status::INSUFFICIENT_RESOURCES;
        };
        *cap_slot = Some(CapSession {
            client: object.client,
            handle: object.handle,
            class: object.class,
            token,
        });
        let st = self.child(object, Kind::SmcSession);
        if st != status::OK {
            let _ = self
                .classes
                .remove_cap_session(object.client, object.handle);
            if token != 0 {
                self.os.release_cap(token);
            }
            return st;
        }
        status::OK
    }

    #[inline(never)]
    fn construct_semsurf(&mut self, object: &ObjectRef, params: &[u8]) -> NvStatus {
        let gpu_id = self
            .classes
            .find(object.client, object.parent)
            .map_or(0, |parent| parent.gpu_id);
        if params.len() >= 16 && quad(params, 8) != 0 {
            return status::INVALID_ARGUMENT;
        }
        let h_sem = if params.len() >= 4 { get(params, 0) } else { 0 };
        let h_max = if params.len() >= 8 { get(params, 4) } else { 0 };
        let mut semsurf_id = 0u32;
        if h_sem != 0 {
            let Some(sem_mem) = self.classes.memory.find(object.client, h_sem) else {
                return status::INVALID_OBJECT_HANDLE;
            };
            let (max_mem, same_as_sem) = if h_max == 0 {
                (None, false)
            } else if h_max == h_sem {
                (None, true)
            } else {
                let Some(m) = self.classes.memory.find(object.client, h_max) else {
                    return status::INVALID_OBJECT_HANDLE;
                };
                (Some(m), false)
            };
            // semsurfConstruct_IMPL takes only memory whose NVOS32_ATTR_LOCATION is PCI; the RUSD object is built
            // with attr 0 (gpushareddataConstruct_IMPL -> memConstructCommon), so a semaphore surface is never made
            // on the GPU's RUSD buffer (GSP-RM writes it; the kernel side would write semaphore values into it)
            if let memory::Backing::System { pages, .. } = sem_mem.backing {
                if self.classes.rusd.is_buffer(sem_mem.gpu, pages) {
                    return status::INVALID_PARAMETER;
                }
            }
            let caps = self.gpus.facts_mut(gpu_id).map_or(0, |g| g.semsurf_caps());
            let monitored_fence = (caps & 1) != 0;
            let is_64bit = (caps & 2) != 0;
            // the same for a separate max-submitted memory, which semsurfConstruct_IMPL maps and checks for
            // NVOS32_ATTR_LOCATION_PCI only without 64-bit semaphores (the kernel side writes max values into it)
            if !is_64bit {
                if let Some(memory::Object {
                    gpu,
                    backing: memory::Backing::System { pages, .. },
                    ..
                }) = max_mem
                {
                    if self.classes.rusd.is_buffer(gpu, pages) {
                        return status::INVALID_PARAMETER;
                    }
                }
            }
            if monitored_fence {
                if let memory::Backing::System { pages, .. } = sem_mem.backing {
                    let shared = self.classes.semsurfs.iter().flatten().any(|existing| {
                        existing.monitored_fence
                            && self
                                .classes
                                .memory
                                .find(0, existing.sem_pin)
                                .is_some_and(|m| {
                                    matches!(
                                        m.backing,
                                        memory::Backing::System { pages: p, .. } if p == pages
                                    )
                                })
                    });
                    if shared {
                        return status::IN_USE;
                    }
                }
            }
            let id = self.classes.next_semsurf_id;
            self.classes.next_semsurf_id = id.wrapping_add(1).max(1);
            let sem_pin_h = 0x8000_0000 | id;
            let mut sem_pin = sem_mem;
            sem_pin.client = 0;
            sem_pin.handle = sem_pin_h;
            sem_pin.duped = true;
            if self.classes.memory.insert(sem_pin).is_err() {
                return status::INSUFFICIENT_RESOURCES;
            }
            let max_pin_h = if let Some(mut m_pin) = max_mem {
                let h = 0x9000_0000 | id;
                m_pin.client = 0;
                m_pin.handle = h;
                m_pin.duped = true;
                if self.classes.memory.insert(m_pin).is_err() {
                    let _ = self.classes.memory.remove(0, sem_pin_h);
                    return status::INSUFFICIENT_RESOURCES;
                }
                h
            } else {
                0
            };
            let rec = SemSurfEntry {
                id,
                refcount: 1,
                gpu: gpu_id,
                sem_pin: sem_pin_h,
                max_pin: max_pin_h,
                same_as_sem,
                is_64bit,
                monitored_fence,
            };
            if self.classes.semsurfs.insert(rec).is_none() {
                let _ = self.classes.memory.remove(0, sem_pin_h);
                if max_pin_h != 0 {
                    let _ = self.classes.memory.remove(0, max_pin_h);
                }
                return status::INSUFFICIENT_RESOURCES;
            }
            // Match `semsurfConstruct_IMPL` (`0x26a879..0x26a8bf`): initialize every slot's
            // monitored-fence threshold (`+0x10`) to `u64::MAX` when monitored fences are enabled.
            if monitored_fence {
                if let memory::Backing::System { pages, .. } = sem_mem.backing {
                    let slots = sem_mem.size / SEMSURF_STRIDE;
                    let init_thresh = u64::MAX.to_le_bytes();
                    let mut i = 0u64;
                    while i < slots {
                        let off = i * SEMSURF_STRIDE + SEMSURF_MONITORED_FENCE_OFF;
                        let _ = self.os.kernel_write(sem_mem.gpu, pages, off, &init_thresh);
                        i += 1;
                    }
                }
            }
            semsurf_id = id;
        }
        let st = self.classes.insert(Entry {
            client: object.client,
            handle: object.handle,
            parent: object.parent,
            kind: Kind::SemaphoreSurface,
            gpu_id,
            instance: semsurf_id,
            cache_instance: None,
            watchdog: Requests::default(),
            resource_locks: [0; 3],
            va_mode: 0,
            va_plain: false,
            default_va_geometry: false,
            dma_offset: 0,
            dma_limit: 0,
            default_pdb: None,
            default_space_id: 0,
            ctxdma_flags: 0,
            ctxdma_offset: 0,
            ctxdma_limit: 0,
            is_notifier: false,
        });
        if st != status::OK && semsurf_id != 0 {
            self.classes
                .release_semsurf_ref(semsurf_id, self.os, self.engine);
        }
        st
    }

    fn ancestor_allows_display_class(&mut self, object: &ObjectRef) -> bool {
        self.classes
            .ancestor_device(object.client, object.parent)
            .and_then(|d| self.gpus.facts_mut(d.gpu_id))
            .is_some_and(|f| f.allows_display_rm_class(object.class))
    }
}

impl<const N: usize, A: RmAlloc> Objects for Bound<'_, N, A> {
    fn construct(
        &mut self,
        object: &ObjectRef,
        _: &'static ResourceDescriptor,
        params: &mut [u8],
        scope: &Scope,
    ) -> NvStatus {
        // On a Turing–Rubin GPU run by GSP-RM these live in GSP-RM (the kernel's gsp_route.rs / gsp_bringup.rs
        // makes them there, or fails the allocation); nvdriver keeps a plain child for the handle: channel groups,
        // context shares, channels, compute/3D/2D/I2M/copy/media objects, display objects, sync/export objects,
        // and events below them. Display-enabled pre-GSP GPUs (Volta Quadro GV100 / TITAN V) also allocate
        // display RM objects (`0x0073`, `0xc370`, `0xc372`, NvDisplay channels) here.
        let is_gsp_only_class = matches!(
            object.class,
            0xa06c
                | 0x9067
                | 0x902d
                | 0x9072
                | 0xa140
                | 0xcd40
                | 0xc46f
                | 0xc56f
                | 0xc86f
                | 0xc96f
                | 0xca6f
                | 0xc5c0
                | 0xc6c0
                | 0xc7c0
                | 0xc9c0
                | 0xcbc0
                | 0xcdc0
                | 0xcec0
                | 0xc597
                | 0xc697
                | 0xc797
                | 0xc997
                | 0xcb97
                | 0xcd97
                | 0xce97
                | 0x9096
                | 0xa040
                | 0xc5b5
                | 0xc6b5
                | 0xc7b5
                | 0xc8b5
                | 0xc9b5
                | 0xcab5
                // Turing–Blackwell NVDEC / NVENC / NVJPG / OFA media engine classes
                | 0xb8b0
                | 0xc4b0
                | 0xc6b0
                | 0xc7b0
                | 0xc9b0
                | 0xcdb0
                | 0xceb0
                | 0xcfb0
                | 0xd1b0
                | 0xb4b7
                | 0xc4b7
                | 0xc7b7
                | 0xc9b7
                | 0xceb7
                | 0xcfb7
                | 0xd0b7
                | 0xd1b7
                | 0xb8d1
                | 0xc4d1
                | 0xc9d1
                | 0xcdd1
                | 0xcfd1
                | 0xb8fa
                | 0xc6fa
                | 0xc7fa
                | 0xc9fa
                | 0xcdfa
                | 0xcefa
                | 0xcffa
                | 0xd1fa
                | 0x00e0
                | 0x00fe
        );
        let is_disp_obj_class =
            crate::gpu::display::DisplayProfile::is_display_rm_class(object.class)
                && !matches!(
                    object.class,
                    0xc371
                        | 0xc671
                        | 0xc771
                        | 0xc971
                        | 0xca71
                        | 0xcb71
                        | 0xc373
                        | 0xc573
                        | 0xc673
                        | 0xc773
                        | 0xc973
                        | 0xca73
                        | 0xcb73
                        | 0xc37d
                        | 0xc57d
                        | 0xc67d
                        | 0xc77d
                        | 0xc97d
                        | 0xca7d
                        | 0xcb7d
                        | 0xc37e
                        | 0xc57e
                        | 0xc67e
                        | 0xc97e
                        | 0xca7e
                        | 0xcb7e
                        | 0xc37b
                        | 0xc57b
                        | 0xc67b
                        | 0xc97b
                        | 0xca7b
                        | 0xcb7b
                        | 0xc37a
                        | 0xc57a
                        | 0xc67a
                        | 0xc97a
                        | 0xca7a
                        | 0xcb7a
                );
        if is_gsp_only_class || is_disp_obj_class {
            if let Some(d) = self.classes.ancestor_device(object.client, object.parent) {
                let allowed = self.gpus.facts_mut(d.gpu_id).is_some_and(|f| {
                    if is_disp_obj_class {
                        f.allows_display_rm_class(object.class)
                    } else {
                        f.uses_gsp_rm()
                    }
                });
                if allowed {
                    return self.child(object, Kind::BinaryApi);
                }
            }
        }
        // Userspace OS events under a GSP-RM BinaryApi parent (e.g. GSP display or GSP channel):
        // register in `events.events` via `self.event()` when a valid source and OS event FD
        // are provided so GSP posted events can be delivered; fall back to a `BinaryApi`
        // placeholder strictly on GSP-RM GPUs when no host OS event registration applies.
        // Pre-GSP GPUs (including display-present GV100) skip this GSP-only fallback and reach
        // `event::Table::construct` directly via the `match object.class` arm below so real
        // registration errors (such as `OBJECT_NOT_FOUND`) are preserved.
        if matches!(object.class, 0x05 | 0x79)
            && self
                .classes
                .find(object.client, object.parent)
                .is_some_and(|p| matches!(p.kind, Kind::BinaryApi))
            && self
                .classes
                .ancestor_device(object.client, object.parent)
                .and_then(|d| self.gpus.facts_mut(d.gpu_id))
                .is_some_and(|f| f.uses_gsp_rm())
        {
            let st = self.event(object, object.class, scope.caller.is_kernel(), params);
            if st == status::OK {
                return status::OK;
            }
            return self.child(object, Kind::BinaryApi);
        }
        match object.class {
            CLASS_DEVICE => self.device(object, params, scope),
            CLASS_SUBDEVICE => self.subdevice(object, params),
            0x2 => {
                let st = self.child(object, Kind::ContextDma);
                if st == status::OK && params.len() >= 12 {
                    if let Some(entry) = self.classes.find_mut(object.client, object.handle) {
                        entry.ctxdma_flags = get(params, 4);
                        entry.instance = get(params, 8);
                        if params.len() >= 24 {
                            let off = quad(params, 16);
                            entry.dma_offset = off;
                            entry.ctxdma_offset = off;
                        }
                        if params.len() >= 32 {
                            let lim = quad(params, 24);
                            entry.dma_limit = lim;
                            entry.ctxdma_limit = lim;
                        }
                    }
                }
                st
            }
            CLASS_BINARY_API
            | CLASS_DEBUGGER
            | CLASS_DEBUGGER_V2
            | CLASS_GF100_PROFILER
            | CLASS_MAXWELL_PROFILER
            | CLASS_MAXWELL_PROFILER_CONTEXT
            | CLASS_MAXWELL_PROFILER_DEVICE
            | CLASS_ACCESS_COUNTER_NOTIFY_BUFFER
            | CLASS_MAXWELL_SEC2
            | CLASS_NVENC_SW_SESSION
            | CLASS_NVFBC_SW_SESSION
            | CLASS_GF100_TIMED_SEMAPHORE_SW
            | CLASS_SUBDEVICE_DIAG
            | CLASS_NV40_I2C
            | CLASS_GF100_DISP_SF_USER
            | CLASS_GF100_ZBC_CLEAR
            | CLASS_MEMORY_MAPPER
            | CLASS_AMPERE_SMC_PARTITION_REF
            | CLASS_AMPERE_SMC_EXEC_PARTITION_REF
            | CLASS_KEPLER_DEVICE_VGPU
            | CLASS_HOST_VGPU_DEVICE
            | CLASS_GRID_DISPLAYLESS
            | CLASS_HOST_VGPU_DEVICE_KERNEL
            | CLASS_AMP_OFA
            | CLASS_ADA_OFA
            | CLASS_HOPPER_OFA
            | CLASS_AMP_NVJPG
            | CLASS_HOPPER_NVJPG
            | CLASS_MEMORY_MULTICAST_FABRIC
            | 0x90e0
            | 0x90e1
            | 0x90e7
            | 0x90e8
            | 0x90ec
            | 0xc3e0
            | 0xc3e1
            | channel::CLASS_FAULT_BUFFER_MAXWELL => self.child(object, Kind::BinaryApi),
            // `NV_SEMAPHORE_SURFACE` (`0x00da`, `semsurfConstruct_IMPL`, 16 B):
            // `+0 hSemaphoreMem`, `+4 hMaxSubmittedMem`, `+8 flags (must be 0)`.
            CLASS_SEMAPHORE_SURFACE => self.construct_semsurf(object, params),
            // `NV01_MEMORY_VIRTUAL` (`0x70`, `NV_MEMORY_VIRTUAL_ALLOCATION_PARAMS`, 24 B):
            // dynamic virtual-address-space handle referencing `hVASpace` at +16 (0 = device default).
            0x70 => {
                if let Some(device) = self.device_above(object) {
                    if !self.classes.memory.has_room() {
                        return status::INSUFFICIENT_RESOURCES;
                    }
                    let raw_vas = if params.len() >= 20 {
                        get(params, 16)
                    } else {
                        0
                    };
                    let h_va_space = if raw_vas == u32::MAX { 0 } else { raw_vas };
                    if h_va_space != 0 {
                        match self.classes.find(object.client, h_va_space) {
                            None => return status::OBJECT_NOT_FOUND,
                            Some(e) if e.kind != Kind::VaSpace => {
                                return status::INVALID_OBJECT_HANDLE;
                            }
                            Some(_) => {}
                        }
                    }
                    let limit = if params.len() >= 16 {
                        quad(params, 8)
                    } else {
                        0
                    };
                    self.memory_entry(
                        object,
                        memory::Object {
                            client: object.client,
                            handle: object.handle,
                            gpu: device.gpu_id,
                            size: limit,
                            backing: Backing::Virtual {
                                space: h_va_space,
                                range: None,
                                pte_kind: 0,
                                page_size: memory::PAGE_4K,
                                sparse: false,
                            },
                            p2p: 0,
                            device_read_only: false,
                            duped: false,
                        },
                    )
                } else {
                    self.child(object, Kind::BinaryApi)
                }
            }
            CLASS_CONFIDENTIAL_COMPUTE => self.child(object, Kind::ConfidentialCompute),
            // `MPS_COMPUTE` (`0x900e`, `MpsApi`, `mps_api.c:35-52`, `resource_list.h:94-103`):
            // host-side non-privileged root-client tag object (`RS_NONE` params, single-instance).
            CLASS_MPS_COMPUTE => self.child(object, Kind::MpsCompute),
            CLASS_AMPERE_SMC_CONFIG_SESSION | CLASS_AMPERE_SMC_MONITOR_SESSION => {
                self.construct_smc_session(object, params, scope)
            }
            vaspace::CLASS_VASPACE => self.va_space(object, params),
            CLASS_P2P => self.p2p_object(object, params),
            vaspace::CLASS_THIRD_PARTY_P2P => self.third_party_p2p(object, params),
            memory::CLASS_VIDEO => self.video_memory(object, params),
            memory::CLASS_SYSTEM => self.system_memory(object, params),
            // `NV01_MEMORY_LOCAL_PRIVILEGED` (`0x3f`, `regmemConstruct_IMPL`): BAR0 register space.
            // NOT admin-gated: the stock userspace GL driver issues exactly this
            // allocation (RM_ALLOC_MEMORY class 0x3f, 0x10000 bytes) inside
            // eglCreateContext for every unprivileged client, and stock RM allows it
            // ([O] ioctl trace, round 38: root status 0x0, uid-1000 status 0x1b here
            // caused EGL_BAD_ALLOC). Denying it breaks all non-root GL.
            memory::CLASS_LOCAL_PRIVILEGED => {
                let bar0_size = self
                    .device_above(object)
                    .and_then(|d| self.gpus.facts_mut(d.gpu_id))
                    .and_then(|f| f.bars)
                    .map_or(0x100_0000, |b| b.bar0_size.max(0x100_0000));
                self.register_window(object, 0, bar0_size, false, false, true)
            }
            // `NV01_MEMORY_LOCAL_USER` (`0xc2`, `_rmAllocMemoryLocalUser`): full-FB alias handle
            // returning FB byte length in `params[0..8]` without reserving VRAM heap.
            0xc2 => {
                let st = self.child(object, Kind::BinaryApi);
                if st == status::OK && params.len() >= 8 {
                    let fb_bytes = self
                        .device_above(object)
                        .and_then(|d| self.gpus.facts_mut(d.gpu_id))
                        .map_or(0x4_0000_0000u64, |f| {
                            if let Some(v) = f.video {
                                (v.last.saturating_add(1).saturating_add(0x3fff_ffff))
                                    & !0x3fff_ffff
                            } else if let Some(b) = f.bars {
                                b.bar1_size.max(0x1000_0000)
                            } else {
                                0x4_0000_0000
                            }
                        });
                    params[0..8].copy_from_slice(&fb_bytes.to_le_bytes());
                }
                st
            }
            memory::CLASS_VIRTUAL => self.virtual_memory(object, params),
            memory::CLASS_OS_DESCRIPTOR => self.os_descriptor_memory(object, params, scope),
            // Usermode doorbell window (`kfifoGetUsermodeMapInfo_GV100` -> `NV_REG_BASE_USERMODE`):
            // BAR0 offset is a GPU architecture property (0x81_0000 on Volta, 0xbb_0000 =
            // NV_VIRTUAL_FUNCTION + 0x30000 on Turing–Blackwell GSP-RM GPUs) regardless of
            // whether the client allocates VOLTA_USERMODE_A (0xc361), TURING_USERMODE_A (0xc461),
            // AMPERE_USERMODE_A (0xc561), HOPPER_USERMODE_A (0xc661), or BLACKWELL_USERMODE_A (0xc761).
            memory::CLASS_USERMODE
            | memory::CLASS_TURING_USERMODE
            | 0xc561
            | memory::CLASS_HOPPER_USERMODE
            | 0xc761
            | 0xc861 => {
                let is_gsp = self
                    .device_above(object)
                    .and_then(|d| self.gpus.facts_mut(d.gpu_id))
                    .is_some_and(|f| f.uses_gsp_rm());
                let base = if is_gsp { 0xbb_0000 } else { 0x81_0000 };
                // NV_HOPPER_USERMODE_A_PARAMS: bBar1Mapping, bPriv
                let bar1 = object.class >= 0xc661 && params.first().is_some_and(|b| *b != 0);
                self.register_window(object, base, 0x1_0000, true, bar1, false)
            }
            // NvDisplay `DispSfUser` (`*71`, `kdispGetDisplaySfUserBaseAndSize_v03_00`: BAR0 0x6f0000, 4 KiB)
            // and `DispCapabilities` (`*73`, `kdispGetDisplayCapsBaseAndSize_v03_00`: BAR0 0x640000, 4 KiB).
            0xc371 | 0xc671 | 0xc771 | 0xc971 | 0xca71 | 0xcb71 => {
                if !self.ancestor_allows_display_class(object) {
                    return status::NOT_SUPPORTED;
                }
                self.register_window(object, 0x6f_0000, 0x1000, false, false, false)
            }
            0xc373 | 0xc573 | 0xc673 | 0xc773 | 0xc973 | 0xca73 | 0xcb73 => {
                if !self.ancestor_allows_display_class(object) {
                    return status::NOT_SUPPORTED;
                }
                self.register_window(object, 0x64_0000, 0x1000, false, false, false)
            }
            // NvDisplay Core / Window / WindowImm / CursorImm channels: register BAR0 user-area
            // window (`_nv040100rm`) so kernel/userspace `NvRmMapMemory` maps PUT/GET registers.
            0xc37d | 0xc57d | 0xc67d | 0xc77d | 0xc97d | 0xca7d | 0xcb7d | 0xc37e | 0xc57e
            | 0xc67e | 0xc97e | 0xca7e | 0xcb7e | 0xc37b | 0xc57b | 0xc67b | 0xc97b | 0xca7b
            | 0xcb7b | 0xc37a | 0xc57a | 0xc67a | 0xc97a | 0xca7a | 0xcb7a => {
                let Some(d) = self.classes.ancestor_device(object.client, object.parent) else {
                    return status::NOT_SUPPORTED;
                };
                let (allowed, is_gsp, head_mask, window_mask) = self
                    .gpus
                    .facts_mut(d.gpu_id)
                    .map_or((false, false, 0, 0), |f| {
                        let is_gsp = f.uses_gsp_rm();
                        let (hmask, wmask) = if is_gsp {
                            (0xff, 0xffff_ffff)
                        } else {
                            f.display_profile()
                                .map_or((0, 0), |p| (p.head_mask(), p.window_mask()))
                        };
                        (
                            f.allows_display_rm_class(object.class),
                            is_gsp,
                            hmask,
                            wmask,
                        )
                    });
                if !allowed {
                    return status::NOT_SUPPORTED;
                }
                use crate::gpu::display::display_channels::{
                    nvdisp_user_area, nvdisp_v0300_channel_num, DispChannelClass,
                };
                let inst = if params.len() >= 4 { get(params, 0) } else { 0 };
                let area = DispChannelClass::from_rm_class(object.class).and_then(|cls| {
                    nvdisp_v0300_channel_num(cls, inst, head_mask, window_mask)
                        .map(|ch| nvdisp_user_area(cls, ch))
                });
                let st = match area {
                    Ok(a) if a.size != 0 => self.register_window(
                        object,
                        u64::from(a.offset),
                        u64::from(a.size),
                        false,
                        false,
                        false,
                    ),
                    Ok(_) | Err(_) if is_gsp => self.child(object, Kind::BinaryApi),
                    Ok(_) => return status::INVALID_ARGUMENT,
                    Err(code) => return NvStatus(code),
                };
                if st == status::OK {
                    if let Some(entry) = self.classes.find_mut(object.client, object.handle) {
                        entry.instance = inst;
                        entry.is_notifier = true;
                    }
                }
                st
            }
            // `NV_MEMORY_EXPORT` (`0x00e0`).
            0x00e0 => self.child(object, Kind::BinaryApi),
            // `RM_USER_SHARED_DATA` (`0xde`): 16 KiB shared-data sysmem buffer.
            memory::CLASS_USER_SHARED_DATA => {
                // a GPU run by GSP-RM 615 maps its one RUSD buffer, whose poll requests the kernel side sends
                // (`rmapi::rusd`); every other GPU keeps the path below
                if let Some(st) = self.shared_data(object) {
                    return st;
                }
                let initial_mask = if params.len() >= 8 {
                    u64::from_le_bytes([
                        params[0], params[1], params[2], params[3], params[4], params[5],
                        params[6], params[7],
                    ])
                } else {
                    0
                };
                let shared_rusd = self.device_above(object).and_then(|d| {
                    self.engine
                        .user_shared_data_backing(d.gpu_id)
                        .map(|t| (d.gpu_id, t))
                });
                let st = if let Some((gpu_id, shared_tok)) = shared_rusd {
                    if !self.classes.memory.has_room() {
                        status::INSUFFICIENT_RESOURCES
                    } else {
                        let shared_backing = Backing::System {
                            pages: shared_tok,
                            contiguous: true,
                            cache: 0,
                            gpu_cacheable: false,
                            kernel_mapped: false,
                            shared: true,
                            pte_kind: 0,
                        };
                        let already_held =
                            self.classes.memory.has_backing_ref(gpu_id, shared_backing);
                        let ret_st = if already_held {
                            status::OK
                        } else {
                            self.os.retain_shared_pages(shared_tok)
                        };
                        if ret_st != status::OK {
                            ret_st
                        } else {
                            let rc = self.memory_entry(
                                object,
                                memory::Object {
                                    client: object.client,
                                    handle: object.handle,
                                    gpu: gpu_id,
                                    size: 0x4000,
                                    backing: shared_backing,
                                    p2p: 0,
                                    device_read_only: false,
                                    duped: false,
                                },
                            );
                            if rc != status::OK && !already_held {
                                self.os.release_shared_pages(shared_tok);
                            }
                            rc
                        }
                    }
                } else {
                    let mut synth = [0u8; memory::PARAMS];
                    put(&mut synth, 0, 0x4e56_5253);
                    put(&mut synth, 24, 0x2a00_0000);
                    put(&mut synth, 64, 0x4000);
                    self.system_memory(object, &mut synth)
                };
                if st != status::OK {
                    return st;
                }
                let Some(device) = self.device_above(object) else {
                    return status::OK;
                };
                let gpu_id = device.gpu_id;
                if self
                    .classes
                    .insert_user_shared_data_poll(
                        object.client,
                        object.handle,
                        gpu_id,
                        initial_mask,
                    )
                    .is_err()
                {
                    if let Some(mem) = self.classes.memory.remove(object.client, object.handle) {
                        if !self.classes.memory.has_backing_ref(mem.gpu, mem.backing) {
                            memory::release(&mem, self.os);
                        }
                    }
                    let _ = self.classes.remove(object.client, object.handle);
                    return status::INSUFFICIENT_RESOURCES;
                }
                let is_rusd_arch = self
                    .gpus
                    .facts_mut(gpu_id)
                    .is_some_and(|f| f.arch()[0] >= 0x170);
                if shared_rusd.is_some()
                    && is_rusd_arch
                    && (initial_mask != 0 || self.has_rusd_poll_pending(gpu_id))
                {
                    let union_mask = self.user_shared_data_poll_union(gpu_id);
                    let poll_st = self
                        .engine
                        .request_user_shared_data_poll(gpu_id, union_mask);
                    if poll_st == status::OK {
                        self.clear_rusd_poll_pending(gpu_id);
                    } else if initial_mask != 0 {
                        self.set_rusd_poll_pending(gpu_id);
                        self.remove_user_shared_data_poll(object.client, object.handle);
                        if let Some(mem) = self.classes.memory.remove(object.client, object.handle)
                        {
                            if !self.classes.memory.has_backing_ref(mem.gpu, mem.backing) {
                                memory::release(&mem, self.os);
                            }
                        }
                        let _ = self.classes.remove(object.client, object.handle);
                        return poll_st;
                    } else {
                        self.set_rusd_poll_pending(gpu_id);
                    }
                }
                status::OK
            }
            memory::CLASS_SUBDEVICE_MASTER => {
                self.register_window(object, 0, 0x1000, false, false, false)
            }
            channel::CLASS_GROUP => self.channel_group(object, params, scope),
            channel::CLASS_SHARE => self.context_share(object, params),
            channel::CLASS_CHANNEL
            | channel::CLASS_CHANNEL_MAXWELL
            | channel::CLASS_CHANNEL_PASCAL => self.gpfifo_channel(object, params, scope),
            channel::CLASS_COMPUTE
            | channel::CLASS_COMPUTE_MAXWELL_A
            | channel::CLASS_COMPUTE_MAXWELL_B
            | channel::CLASS_COMPUTE_PASCAL_A
            | channel::CLASS_COMPUTE_PASCAL_B
            | channel::CLASS_3D_VOLTA
            | channel::CLASS_TWOD
            | channel::CLASS_COPY
            | channel::CLASS_COPY_MAXWELL
            | channel::CLASS_COPY_PASCAL_A
            | channel::CLASS_COPY_PASCAL_B
            | channel::CLASS_NVDEC_GM107
            | channel::CLASS_NVENC_GM107
            | channel::CLASS_NVDEC_GP104
            | channel::CLASS_NVDEC
            | channel::CLASS_NVENC_GP104
            | channel::CLASS_NVENC => self.engine_object(object, params),
            event::CLASS_OS_EVENT
            | event::CLASS_KERNEL_CALLBACK
            | event::CLASS_KERNEL_CALLBACK_EX => {
                self.event(object, object.class, scope.caller.is_kernel(), params)
            }
            // No other class has a constructor yet.
            _ => status::NOT_SUPPORTED,
        }
    }

    fn destruct(&mut self, object: &ObjectRef) {
        #[cfg(test)]
        self.classes.destroyed.push(object.handle);
        // An event's own registration, and (rmapiFreeResourcePrologue) those on a freed source.
        let mut from = 0;
        while let Some((idx, ev)) = self
            .classes
            .events
            .release(object.client, object.handle, from)
        {
            from = idx + 1;
            if ev.callback_fn != 0 {
                self.os.cancel_kernel_event(ev.gpu_id, ev.client, ev.handle);
            }
        }
        let entry_kind = self
            .classes
            .find(object.client, object.handle)
            .map(|entry| entry.kind);
        match entry_kind {
            Some(Kind::EngineObject) => {
                let classes = &mut *self.classes;
                let view = View {
                    entries: &classes.entries,
                    spaces: &classes.spaces,
                    memory: &classes.memory,
                    gpus: &*self.gpus,
                    device: None,
                };
                classes.channels.object_free(
                    &mut *self.engine,
                    &view,
                    object.client,
                    object.handle,
                );
            }
            Some(Kind::Channel) => {
                let channel = self.classes.channels.channel(object.client, object.handle);
                let channel_gpu = channel.map_or(0, |c| c.gpu);
                let os = &mut *self.os;
                self.classes
                    .memory
                    .drop_mappings(object.client, object.handle, |mapping| {
                        if mapping.userd_cookie != 0 {
                            os.unmap_pascal_userd(mapping.userd_cookie);
                        } else if mapping.video || mapping.kernel_io || mapping.bar1_cookie != 0 {
                            memory::release_video_mapping(os, channel_gpu, mapping);
                        }
                    });
                self.classes.channels.channel_free_with_memory(
                    &mut *self.engine,
                    &mut self.classes.memory,
                    self.os,
                    object.client,
                    object.handle,
                );
                // The channel held a reference on the descriptor of its USERD memory: an
                // object that was freed meanwhile gives its frames back with the last
                // such channel.
                if let Some(channel) = channel {
                    if channel.userd_aperture != Aperture::Video
                        || (!channel.internal_userd && channel.userd_memory == 0)
                    {
                        channel::release_userd_orphan(
                            &self.classes.channels,
                            &mut self.classes.memory,
                            self.os,
                            channel.gpu,
                            channel.userd_aperture,
                            channel.userd_base,
                            channel.userd_pages,
                        );
                    }
                }
            }
            Some(Kind::ContextShare) => self
                .classes
                .channels
                .share_free(object.client, object.handle),
            Some(Kind::ChannelGroup) => {
                self.classes
                    .channels
                    .group_free(&mut *self.engine, object.client, object.handle)
            }
            Some(Kind::SmcSession) => {
                if let Some(token) = self
                    .classes
                    .remove_cap_session(object.client, object.handle)
                {
                    if token != 0 {
                        self.os.release_cap(token);
                    }
                }
            }
            Some(Kind::P2p) => {
                if let Some(link) = self
                    .classes
                    .p2p_links
                    .iter()
                    .flatten()
                    .find(|l| l.client == object.client && l.handle == object.handle)
                    .copied()
                {
                    if link.gpu_a != link.gpu_b {
                        self.engine.p2p_mailbox_teardown(link.gpu_a, link.gpu_b);
                    }
                }
            }
            // An internal child of a channel-class constructor (no entry of its own).
            None => {
                if object.class == channel::CLASS_GROUP {
                    self.classes.channels.group_free(
                        &mut *self.engine,
                        object.client,
                        object.handle,
                    );
                } else {
                    self.classes.channels.internal_free_with_memory(
                        &mut *self.engine,
                        &mut self.classes.memory,
                        self.os,
                        object.client,
                        object.handle,
                    );
                }
            }
            _ => {}
        }
        // A video memory object that still holds the USERD of a live channel: the frames
        // Freeing a USERD memory object immediately returns its frames to the allocator
        // (verified against the executed original in chan-channel-free line 38818).
        let held_by_channel = if !self.classes.channels.channels.is_empty()
            && entry_kind.is_none_or(|k| k == Kind::Memory)
        {
            self.classes
                .channels
                .userd_released(object.client, object.handle)
        } else {
            false
        };
        // Check upfront whether `object` is a `FLAG_SPARSE` virtual reservation and whether any
        // other live memory handle (e.g. from `RM_DUP_OBJECT`) still shares that reservation.
        let sparse_cleanup_target = if entry_kind.is_none_or(|k| k == Kind::Memory) {
            self.classes
                .memory
                .find(object.client, object.handle)
                .and_then(|mem| {
                    let Backing::Virtual {
                        space,
                        range: Some(ext),
                        sparse: true,
                        ..
                    } = mem.backing
                    else {
                        return None;
                    };
                    let len = ext.last.saturating_sub(ext.base).saturating_add(1);
                    if len == 0 {
                        return None;
                    }
                    let resolved_dir = self.classes.resolve_space_page_dir_checked_with_gpu(
                        object.client,
                        space,
                        object.parent,
                        object.handle,
                    );
                    let space_pdb_opt = match resolved_dir {
                        Ok(Some((_, dir))) if dir.sysmem => None,
                        Ok(Some((_, dir))) => Some(dir.address),
                        Ok(None) => Some(0),
                        Err(_) => None,
                    };
                    let space_id = self.classes.resolve_space_id(
                        object.client,
                        space,
                        object.parent,
                        object.handle,
                    );
                    let other_ref = self.classes.has_other_sparse_virtual_ref(
                        object.client,
                        object.handle,
                        mem.gpu,
                        space,
                        space_pdb_opt.unwrap_or(0),
                        space_id,
                        ext,
                        mem.duped,
                    );
                    Some((mem.gpu, ext, len, space_pdb_opt, space_id, other_ref))
                })
        } else {
            None
        };
        let other_sparse_ref = sparse_cleanup_target.and_then(|(_, _, _, _, _, other)| other);
        let sparse_has_other_ref = other_sparse_ref.is_some();
        // If this object is a sparse virtual DMA allocation being destroyed, retarget any existing
        // pending_cleanup records to a surviving duplicate handle (preserving sparse restoration)
        // or detach them before draining so handle recycling cannot falsely match a later
        // allocation; when this is the LAST live reference, also clear `dma_sparse` on any
        // overlapping pending_cleanup records in the same space so a deferred sibling unmap can
        // never reinstall `SPARSE_PTE` after the reservation is freed.
        if self.classes.dma_maps_pending > 0 {
            let dtotal = self.classes.dma_maps.len();
            for idx in 0..dtotal {
                let Some(mut rec) = self.classes.dma_maps[idx] else {
                    continue;
                };
                if !rec.pending_cleanup {
                    continue;
                }
                let mut changed = false;
                if rec.client == object.client && rec.dma == object.handle {
                    if let Some((surv_client, surv_handle)) = other_sparse_ref {
                        rec.client = surv_client;
                        rec.dma = surv_handle;
                        rec.dma_sparse = true;
                    } else {
                        rec.client = 0;
                        rec.dma = 0;
                        rec.dma_sparse = false;
                    }
                    changed = true;
                }
                if let Some((gpu, ext, len, Some(space_pdb), space_id, None)) =
                    sparse_cleanup_target
                {
                    let ext_end = ext.base.saturating_add(len);
                    if rec.dma_sparse
                        && rec.size != 0
                        && dma_record_matches_space(&rec, gpu, space_pdb, space_id)
                        && rec.va < ext_end
                        && rec.va.saturating_add(rec.size) > ext.base
                    {
                        rec.client = 0;
                        rec.dma = 0;
                        rec.dma_sparse = false;
                        changed = true;
                    }
                }
                if changed {
                    self.classes.dma_map_set(idx, rec);
                }
            }
            self.drain_pending_unmap_cleanups();
        }
        if object.class == rusd::CLASS && self.classes.user_shared_data_polls_live > 0 {
            if let Some((gpu_id, prev_mask)) =
                self.remove_user_shared_data_poll(object.client, object.handle)
            {
                if (prev_mask != 0 || self.has_rusd_poll_pending(gpu_id))
                    && self.engine.user_shared_data_backing(gpu_id).is_some()
                    && self
                        .gpus
                        .facts_mut(gpu_id)
                        .is_some_and(|f| f.arch()[0] >= 0x170)
                {
                    let union_mask = self.user_shared_data_poll_union(gpu_id);
                    let st = self
                        .engine
                        .request_user_shared_data_poll(gpu_id, union_mask);
                    if st == status::OK {
                        self.clear_rusd_poll_pending(gpu_id);
                    } else {
                        self.set_rusd_poll_pending(gpu_id);
                    }
                }
            }
        }
        // Tear down any RM_MAP_MEMORY_DMA mappings referencing this handle (either as the
        // virtual DMA object, ContextDma, or backing memory) before releasing the backing.
        if self
            .classes
            .dma_maps_active_may_ref(object.client, object.handle)
        {
            let dtotal = self.classes.dma_maps.len();
            for idx in 0..dtotal {
                let Some(rec) = self.classes.dma_maps[idx] else {
                    continue;
                };
                if !rec.pending_cleanup
                    && rec.client == object.client
                    && (rec.dma == object.handle
                        || rec.memory == object.handle
                        || rec.resolved_mem == object.handle)
                {
                    let restore_sparse =
                        rec.dma_sparse && (rec.dma != object.handle || sparse_has_other_ref);
                    let can_release = if !self.engine.has_engine() && !rec.hw_mapped {
                        true
                    } else {
                        let st = self.unmap_range_for_space(
                            rec.gpu,
                            rec.space_pdb,
                            rec.space_id,
                            rec.va,
                            rec.size,
                            restore_sparse,
                        );
                        st == status::OK
                            || (self.engine.has_engine()
                                && !self
                                    .engine
                                    .space_active(rec.gpu, rec.space_pdb, rec.space_id))
                    };
                    if can_release {
                        let _ = self.classes.dma_map_clear(idx);
                        if let Some(b) = rec.phys_backing {
                            self.classes.unpin_and_release_backing(
                                self.os,
                                self.engine,
                                rec.phys_gpu,
                                rec.phys_size,
                                b,
                            );
                        }
                    } else {
                        let (next_client, next_dma) = if restore_sparse {
                            if rec.dma != object.handle {
                                (rec.client, rec.dma)
                            } else if let Some((surv_client, surv_handle)) = other_sparse_ref {
                                (surv_client, surv_handle)
                            } else {
                                (0, 0)
                            }
                        } else {
                            (0, 0)
                        };
                        self.classes.dma_map_set(
                            idx,
                            DmaMapRecord {
                                client: next_client,
                                dma: next_dma,
                                memory: 0,
                                resolved_mem: 0,
                                pending_cleanup: true,
                                dma_sparse: restore_sparse && next_client != 0 && next_dma != 0,
                                ..rec
                            },
                        );
                    }
                }
            }
        }
        // When freeing the LAST live reference to a `FLAG_SPARSE` virtual reservation on a live
        // engine, clear any restored `SPARSE_PTE` entries back to invalid `0` and confirm
        // retirement BEFORE releasing the software VA range. Pre-reserve a `dma_maps` slot so an
        // unconfirmed unmap can record a retryable `pending_cleanup` entry; if recording still
        // fails, retain a `client: 0, handle: 0` quarantined virtual reservation keyed by
        // `(gpu, space_pdb, space_id)` so no client sharing that root can reuse the VA range.
        let mut keep_sparse_orphan: Option<(u64, u64)> = None;
        if self.engine.has_engine() {
            if let Some((gpu, ext, len, Some(space_pdb), space_id, None)) = sparse_cleanup_target {
                let _ = self.classes.dma_maps.reserve_extra(1);
                let st = self.unmap_range_for_space(gpu, space_pdb, space_id, ext.base, len, false);
                let retired =
                    st == status::OK || !self.engine.space_active(gpu, space_pdb, space_id);
                if !retired
                    && self
                        .classes
                        .record_dma_map(DmaMapRecord {
                            client: 0,
                            dma: 0,
                            memory: 0,
                            resolved_mem: 0,
                            gpu,
                            space_pdb,
                            space_id,
                            va: ext.base,
                            size: len,
                            phys_gpu: gpu,
                            phys_size: 0,
                            phys_backing: None,
                            pending_cleanup: true,
                            hw_mapped: true,
                            mem_mapper_cleanup: false,
                            dma_sparse: false,
                        })
                        .is_err()
                {
                    keep_sparse_orphan = Some((space_pdb, space_id));
                }
            }
        }
        if object.class == rusd::CLASS {
            self.classes
                .rusd
                .remove_object(object.client, object.handle);
        }
        if let Some(memory) = self.classes.memory.remove(object.client, object.handle) {
            if let Some((orphan_pdb, orphan_sid)) = keep_sparse_orphan {
                if let Backing::Virtual {
                    range: Some(ext), ..
                } = memory.backing
                {
                    let _ = self.classes.memory.insert(memory::Object {
                        client: 0,
                        handle: 0,
                        gpu: memory.gpu,
                        size: memory.size,
                        backing: Backing::QuarantinedVirtual {
                            space_pdb: orphan_pdb,
                            space_id: orphan_sid,
                            range: ext,
                        },
                        p2p: 0,
                        device_read_only: false,
                        duped: false,
                    });
                }
            }
            // The object's CPU mappings end with it, in the order they were made.
            let os = &mut *self.os;
            self.classes
                .memory
                .drop_mappings(object.client, object.handle, |mapping| {
                    match memory.backing {
                        Backing::System { pages, .. } => os.user_unmap(pages, mapping.address),
                        Backing::Video { .. } => {
                            memory::release_video_mapping(os, memory.gpu, mapping);
                        }
                        Backing::Register { .. } => {
                            if mapping.kernel {
                                os.kernel_unmap_io(mapping.address);
                            } else {
                                os.unmap_register(memory.gpu, mapping.address);
                            }
                        }
                        _ => {}
                    }
                });
            if let Backing::System { pages, .. } = memory.backing {
                let keep_orphan = (held_by_channel
                    || !self
                        .classes
                        .memory
                        .has_backing_ref(memory.gpu, memory.backing))
                    && self.classes.channels.has_sysmem_userd(pages);
                if keep_orphan && !self.classes.memory.has_system_orphan(pages) {
                    let mut orphan = memory;
                    orphan.client = 0;
                    orphan.handle = 0;
                    let _ = self.classes.memory.insert(orphan);
                }
            }
            self.classes.release_backing_if_unreferenced(
                self.os,
                self.engine,
                memory.gpu,
                memory.size,
                memory.backing,
            );
        }
        if object.client == object.handle {
            self.classes.remove_client(self.os, object.client);
            return;
        }
        let Some(entry) = self.classes.remove(object.client, object.handle) else {
            return;
        };
        if entry.kind == Kind::SemaphoreSurface && entry.instance != 0 {
            if !self
                .classes
                .has_client_semsurf_handle(object.client, entry.instance)
            {
                self.classes
                    .remove_client_semsurf_waiters(object.client, entry.instance, self.os);
                self.os
                    .cancel_kernel_event(entry.gpu_id, object.client, object.handle);
            }
            self.classes
                .release_semsurf_ref(entry.instance, self.os, self.engine);
        }
        if entry.kind == Kind::VaSpace {
            self.classes
                .memory
                .drop_orphans(object.client, object.handle);
        }
        // subdeviceDestruct: the client's compute-mode reservation goes with any of its
        // subdevices on that GPU.
        if entry.kind == Kind::Subdevice {
            if let Some(gpu) = self.gpus.facts_mut(entry.gpu_id) {
                if gpu.props.compute_reservation == object.client {
                    gpu.props.compute_reservation = 0;
                }
                // subdeviceDestruct: reclaim any resource locks (`0x20808163`) held by this
                // subdevice so crashed/killed encoders cannot permanently leak NVENC slots.
                for kind in 0..entry.resource_locks.len() {
                    gpu.props.resource_locks[kind] =
                        gpu.props.resource_locks[kind].saturating_sub(entry.resource_locks[kind]);
                }
                // subdeviceDestruct: its watchdog requests are released.
                let mut requests = entry.watchdog;
                kernel_rc::change_state(
                    &mut gpu.props.watchdog,
                    &mut requests,
                    kernel_rc::OP_CLIENT_DESTRUCTION,
                );
            }
        }
    }

    fn client_control(&mut self, client: u32, cmd: u32, params: &mut [u8]) -> NvStatus {
        match cmd {
            memory::CMD_ADDR_SPACE_TYPE => self.address_space_type(client, params),
            0x275 => self.gpu_uuid_from_gpu_id(params),
            _ => status::NOT_SUPPORTED,
        }
    }

    fn may_have_dependants(&self, object: &ObjectRef) -> bool {
        if matches!(
            object.class,
            vaspace::CLASS_VASPACE
                | channel::CLASS_PHYSICAL_CHANNEL
                | channel::CLASS_GROUP_CONTEXT
                | channel::CLASS_SHARE
        ) {
            return true;
        }
        let client = object.client;
        let handle = object.handle;
        if !self.classes.channels.channels.is_empty()
            && self.classes.channels.channels.iter().flatten().any(|ch| {
                ch.client == client
                    && (ch.share == handle
                        || ch.notifier.is_some_and(|n| n.memory == handle))
            })
        {
            return true;
        }
        self.classes.p2p_live > 0
            && self
                .classes
                .p2p
                .iter()
                .flatten()
                .any(|entry| entry.client == client && entry.state.depends_on(handle))
    }

    fn depends_on(&self, candidate: &ObjectRef, object: &ObjectRef) -> bool {
        let client = object.client;
        if candidate.client != client || candidate.handle == object.handle {
            return false;
        }
        // A reservation, context share, or channel group in an address space depends on it.
        if object.class == vaspace::CLASS_VASPACE {
            if self.classes.memory.find(client, candidate.handle).is_some_and(
                |m| matches!(m.backing, Backing::Virtual { space, .. } if space == object.handle),
            ) {
                return true;
            }
            if self
                .classes
                .channels
                .share(client, candidate.handle)
                .is_some_and(|share| share.space == object.handle)
            {
                return true;
            }
            if self
                .classes
                .channels
                .group(client, candidate.handle)
                .is_some_and(|group| group.space == Some(object.handle))
            {
                return true;
            }
        }
        let channels = &self.classes.channels;
        // Channel depends on its error notifier and on its context share.
        if let Some(ch) = channels.channel(client, candidate.handle) {
            if ch.notifier.is_some_and(|n| n.memory == object.handle) || ch.share == object.handle {
                return true;
            }
        }
        // The physical channel (0xc572) is a child of its channel, so it needs no dependency
        // on it. Engine objects (0xc3b5, etc.) on a channel depend on its physical channel.
        if object.class == channel::CLASS_PHYSICAL_CHANNEL
            && channels
                .channel(client, candidate.parent)
                .is_some_and(|ch| ch.physical == object.handle)
        {
            return true;
        }
        // Context shares (0x9067) and channels (0xc36f) of a group depend on the group's
        // class 0x93 object (kernel_ctxshare.c:168, kernel_channel.c:1054).
        if object.class == channel::CLASS_GROUP_CONTEXT {
            if candidate.class == channel::CLASS_SHARE
                && channels
                    .share(client, candidate.handle)
                    .is_some_and(|share| {
                        channels
                            .group(client, share.group)
                            .is_some_and(|group| group.context == object.handle)
                    })
            {
                return true;
            }
            if let Some(ch) = channels.channel(client, candidate.handle) {
                if channels
                    .group(client, ch.group)
                    .is_some_and(|group| group.context == object.handle)
                {
                    return true;
                }
            }
        }
        // P2P depends on its registered memory objects.
        self.classes.p2p_live > 0
            && self.classes.p2p.iter().flatten().any(|entry| {
                entry.client == client
                    && entry.handle == candidate.handle
                    && entry.state.depends_on(object.handle)
            })
    }

    fn nested_free(&self, object: &ObjectRef) -> Option<u32> {
        let channels = &self.classes.channels;
        if object.class == channel::CLASS_GROUP_CONTEXT {
            if channels.groups.is_empty() {
                return None;
            }
            return channels
                .groups
                .iter()
                .flatten()
                .find(|g| g.client == object.client && g.context == object.handle)
                .map(|g| g.graphics_context)
                .filter(|h| *h != 0);
        }
        if channels.channels.is_empty()
            || !matches!(
                object.class,
                channel::CLASS_CHANNEL
                    | channel::CLASS_CHANNEL_MAXWELL
                    | channel::CLASS_CHANNEL_PASCAL
            )
        {
            return None;
        }
        channels
            .channel(object.client, object.handle)
            .map(|ch| ch.rm_group)
            .filter(|h| *h != 0)
    }

    fn control(
        &mut self,
        object: &ObjectRef,
        method: &ControlMethod,
        params: &mut [u8],
    ) -> NvStatus {
        let Some(entry) = self.classes.find(object.client, object.handle) else {
            return status::NOT_SUPPORTED;
        };
        let system = self.gpus.props;
        if method.id == CMD_CC_CAPABILITIES {
            return cc_capabilities(&system, params);
        }
        if matches!(
            entry.kind,
            Kind::ChannelGroup | Kind::ContextShare | Kind::Channel | Kind::EngineObject
        ) || matches!(
            method.id,
            channel::CMD_CHANNEL_LIST
                | channel::CMD_CTX_BUFFER_SIZE
                | channel::CMD_PROMOTE_CTX
                | channel::CMD_EVICT_CTX
        ) {
            return self.channel_control(object, &entry, method.id, params);
        }
        if matches!(
            method.id,
            memory::CMD_P2P_REGISTER_VIDMEM | memory::CMD_P2P_UNREGISTER_VIDMEM
        ) {
            return self.p2p_video_memory(
                object,
                method.id == memory::CMD_P2P_REGISTER_VIDMEM,
                params,
            );
        }
        if method.id == memory::CMD_MEM_SURFACE_INFO {
            // `NV0041_CTRL_CMD_GET_SURFACE_INFO` (`_nv043653rm`): fills `(index, data)`
            // pairs in the nested `surfaceInfoList` buffer.
            if entry.kind != Kind::Memory || params.len() != 16 {
                return status::INVALID_ARGUMENT;
            }
            let count = get(params, 0) as usize;
            let list_ptr = u64::from_le_bytes(params[8..16].try_into().unwrap());
            if count == 0 || list_ptr == 0 {
                return status::OK;
            }
            if self.nested.len() < count * 8 {
                return status::INVALID_ARGUMENT;
            }
            let Some(mem) = self.classes.memory.find(object.client, object.handle) else {
                return status::OBJECT_NOT_FOUND;
            };
            let mut i = 0;
            while i < count {
                let idx = get(self.nested, i * 8);
                let val = match idx {
                    1 => 0, // ATTRS (uncompressed, non-tiled)
                    2 => mem.size as u32,
                    3 => (mem.size >> 32) as u32,
                    5 => 0, // COMPR_COVERAGE
                    7 => {
                        let pages = mem.size >> 12;
                        if pages > u32::MAX as u64 {
                            return status::OUT_OF_RANGE;
                        }
                        pages as u32
                    }
                    8 => 0, // ATTRS2
                    9 => match mem.backing {
                        Backing::Video { .. } => 2, // ADDR_SPACE_FBMEM
                        Backing::System { .. } | Backing::UserPages { .. } => 1, // ADDR_SPACE_SYSMEM
                        _ => 0,
                    },
                    _ => return status::INVALID_ARGUMENT,
                };
                put(self.nested, i * 8 + 4, val);
                i += 1;
            }
            return status::OK;
        }
        if method.id == memory::CMD_MEM_PAGE_SIZE {
            // `_nv043651rm`: returns the memory descriptor's page size (u64).
            if entry.kind != Kind::Memory || params.len() != 8 {
                return status::INVALID_ARGUMENT;
            }
            let page = self
                .classes
                .memory
                .find(object.client, object.handle)
                .map_or(0x1000, |m| match m.backing {
                    Backing::Video { page, .. } => page,
                    _ => 0x1000,
                });
            params[0..8].copy_from_slice(&page.to_le_bytes());
            return status::OK;
        }
        let gsp_short_name = self.gpus.gpu_short_name(entry.gpu_id);
        let Some(gpu) = self.gpus.facts_mut(entry.gpu_id) else {
            // The GPU left the driver while the object was alive.
            return status::INVALID_STATE;
        };
        if gpu.boot0 == 0 {
            return status::NOT_SUPPORTED;
        }
        if method.id == ctrl_ext10::CMD_CLS_00DE_0001 {
            if object.class != memory::CLASS_USER_SHARED_DATA {
                return status::INVALID_OBJECT;
            }
            if params.len() < 8 {
                return status::INVALID_PARAM_STRUCT;
            }
            let gpu_id = entry.gpu_id;
            if gpu.arch()[0] >= 0x170 && self.engine.user_shared_data_backing(gpu_id).is_some() {
                let requested_mask = u64::from_le_bytes([
                    params[0], params[1], params[2], params[3], params[4], params[5], params[6],
                    params[7],
                ]);
                return self.handle_user_shared_data_poll(
                    object.client,
                    object.handle,
                    gpu_id,
                    requested_mask,
                );
            }
            return status::OK;
        }
        match method.id {
            // One GPU per device: this driver builds no multi-GPU devices.
            CMD_NUM_SUBDEVICES => {
                put(params, 0, 1);
                status::OK
            }
            // 0x800281 `_nv022212rm` [A]: single-GPU subdevice mask (1) and per-index bit (1, 0..).
            CMD_GPU_GET_SUBDEVICE_MASKS => {
                clear(params);
                put(params, 0, 1);
                put(params, 4, 1);
                status::OK
            }
            // 0x800282 `_nv022216rm` [A]: validates subdevice <= 1, then headless GV100 has no OBJDISP -> INVALID_STATE (0x40).
            CMD_GPU_SET_DISPLAY_OWNER => {
                if get(params, 0) > 1 {
                    status::INVALID_ARGUMENT
                } else {
                    status::INVALID_STATE
                }
            }
            // 0x800283 `_nv022204rm` [A]: single-GPU display owner is subdevice 0.
            CMD_GPU_GET_DISPLAY_OWNER => {
                put(params, 0, 0);
                status::OK
            }
            // 0x800285 `_nv022220rm` [A]: headless GV100 has no OBJDISP -> INVALID_STATE (0x40).
            CMD_GPU_SET_VIDLINK => status::INVALID_STATE,
            // 0x90e60101 `_nv029304rm`: Intr+0x358 (`_nv037558rm`: FB 0x2000 | LTC 0x0200_0000
            // | GR0 0x1000) and Intr+0x360 (`_nv037615rm`: NVLINK 0x0040_0000) at NV_PMC_INTR_0.
            memory::CMD_MASTER_ERROR_INTR => {
                if object.class != memory::CLASS_SUBDEVICE_MASTER {
                    return status::INVALID_OBJECT;
                }
                const ECC_MASK: u32 = 0x0200_3000;
                const NVLINK_MASK: u32 = 0x0040_0000;
                put(params, 0, 0x100);
                put(params, 4, ECC_MASK);
                put(params, 8, ECC_MASK);
                put(params, 12, NVLINK_MASK);
                status::OK
            }
            CMD_VIRTUALIZATION_MODE => virtualization_mode(&system, &gpu.props, params),
            CMD_SIMULATION_INFO => simulation_info(&gpu.props, params),
            CMD_QUERY_COMPUTE_MODE_RULES => {
                put(params, 0, gpu.props.compute_mode_rules);
                status::OK
            }
            CMD_ACQUIRE_COMPUTE_MODE_RESERVATION => {
                acquire_reservation(&mut gpu.props, object.client)
            }
            CMD_RELEASE_COMPUTE_MODE_RESERVATION => {
                release_reservation(&mut gpu.props, object.client)
            }
            CMD_ARCH_INFO => arch_info(gpu, params),
            // 0x20801702 `_nv058224rm` [D]: NV2080_CTRL_CMD_MC_SERVICE_INTERRUPTS (4 bytes).
            CMD_MC_SERVICE_INTERRUPTS => status::OK,
            // 0x20801703 `_nv058221rm` [D]: NV2080_CTRL_CMD_MC_GET_MANUFACTURER (4 bytes, GPU+0xcf0).
            CMD_MC_GET_MANUFACTURER => {
                put(params, 0, 0x10de);
                status::OK
            }
            CMD_PCI_INFO => pci_info(gpu, params),
            CMD_PCI_INFO_V2 => pci_info_v2(gpu, params),
            CMD_PCI_BAR_INFO => match &gpu.bars {
                Some(bars) => pci_bar_info(bars, params),
                None => status::NOT_SUPPORTED,
            },
            // Tesla P100 PCIe 16 GB: the PDI stock prints there [O], when the words were read.
            CMD_GPU_INFO_V2
                if gpu.is_gp100()
                    && gpu.pci_device_id >> 16 == 0x15f8
                    && gpu.gp100_pdi.is_some() =>
            {
                gpu_info_v2_for_gpu(
                    gpu.gp100_pdi.unwrap_or_default(),
                    is_multi_gpu_board(gpu.pci_device_id, gpu.pci_subsystem_id),
                    Some(&gpu.props),
                    params,
                )
            }
            CMD_GPU_INFO_V2 => {
                let pdi = if gpu.uuid.iter().any(|&b| b != 0) {
                    u64::from_le_bytes([
                        gpu.uuid[0],
                        gpu.uuid[1],
                        gpu.uuid[2],
                        gpu.uuid[3],
                        gpu.uuid[4],
                        gpu.uuid[5],
                        0,
                        0,
                    ])
                } else {
                    0x0000_d2c3_d23f_25ce
                };
                gpu_info_v2_for_gpu(
                    pdi,
                    is_multi_gpu_board(gpu.pci_device_id, gpu.pci_subsystem_id),
                    Some(&gpu.props),
                    params,
                )
            }
            CMD_BUS_INFO | CMD_BUS_INFO_V2 => {
                let family = ArchFamily::from_boot42_arch(gpu.arch()[0] >> 4);
                if method.id == CMD_BUS_INFO_V2 {
                    bus_info_v2_for_family(entry.gpu_id, family, gpu.pcie_link_caps, params)
                } else {
                    bus_info_v1_for_family(
                        entry.gpu_id,
                        family,
                        gpu.pcie_link_caps,
                        params,
                        self.nested,
                    )
                }
            }
            CMD_BIOS_INFO => crate::rmapi::nvml_ctrl::bios_info_v1_with_version(
                gpu.bios_version,
                gpu.bios_oem_version,
                params,
                self.nested,
            ),
            CMD_GPU_QUERY_ECC_CONFIGURATION => {
                crate::rmapi::nvml_ctrl::gpu_query_ecc_configuration(gpu.ecc_enabled, params)
            }
            // Tesla P100 PCIe 16 GB: board info, InfoROM image and object versions from the
            // InfoROM flash file system [O], which the flat-object scan below does not read.
            // Other chips and boards, and a P100 whose file system was not found, keep the
            // answers below.
            CMD_GPU_GET_OEM_BOARD_INFO if gpu.gp100_pcie_16gb_inforom().is_some() => {
                crate::rmapi::nvml_ctrl::gp100_oem_board_info(gpu.gp100_pcie_16gb_inforom(), params)
            }
            CMD_GPU_GET_INFOROM_OBJECT_VERSION if gpu.gp100_pcie_16gb_inforom().is_some() => {
                crate::rmapi::nvml_ctrl::gp100_inforom_object_version(
                    gpu.gp100_pcie_16gb_inforom(),
                    params,
                )
            }
            CMD_GPU_GET_INFOROM_IMAGE_VERSION if gpu.gp100_pcie_16gb_inforom().is_some() => {
                crate::rmapi::nvml_ctrl::gp100_inforom_image_version(
                    gpu.gp100_pcie_16gb_inforom(),
                    params,
                )
            }
            CMD_GPU_GET_OEM_BOARD_INFO => {
                if params.len() < 136 {
                    return status::INVALID_PARAM_STRUCT;
                }
                clear(params);
                if gpu.props.inforom_valid
                    && (gpu.props.inforom_obd_valid
                        || gpu.props.inforom_build_date != 0
                        || gpu.props.inforom_marketing[0] != 0
                        || gpu.props.inforom_serial[0] != 0
                        || gpu.props.inforom_part[0] != 0)
                {
                    put(params, 0x00, gpu.props.inforom_build_date);
                    if gpu.props.inforom_marketing[0] != 0 {
                        let mut i = 0usize;
                        while i < 24 {
                            params[0x04 + i] =
                                core::hint::black_box(gpu.props.inforom_marketing[i]);
                            i += 1;
                        }
                    }
                    if gpu.props.inforom_serial[0] != 0 {
                        let mut i = 0usize;
                        while i < 16 {
                            params[0x1c + i] = core::hint::black_box(gpu.props.inforom_serial[i]);
                            i += 1;
                        }
                    }
                    if gpu.props.inforom_part[0] != 0 {
                        let mut i = 0usize;
                        while i < 20 {
                            params[0x44 + i] = core::hint::black_box(gpu.props.inforom_part[i]);
                            i += 1;
                        }
                    }
                    status::OK
                } else {
                    status::NOT_SUPPORTED
                }
            }
            CMD_GPU_GET_INFOROM_OBJECT_VERSION => {
                crate::rmapi::nvml_ctrl::gpu_inforom_object_version(params, gpu.pci_device_id)
            }
            // 0x2080_1357 `_nv058241rm` (4 B): stock 595.104.02 on GA104 (10de:2484)
            // and TU104GL (10de:1eb1) answers OK with four zero bytes (captured
            // 2026-12-11, tools/ioctl_capture, both dies). The extended batch answers
            // NOT_SUPPORTED everywhere from the GV100 REA, and stock-580 recorded 0x56
            // for this control on GP102 (#371) — the answer is board-dependent. Only
            // the captured boards diverge, so they are intercepted here; every other
            // device keeps falling through to the extended batch.
            ctrl_ext3::CMD_FB_1357 if matches!(gpu.pci_device_id >> 16, 0x2484 | 0x1eb1) => {
                clear(params);
                status::OK
            }
            CMD_GPU_GET_INFOROM_IMAGE_VERSION => {
                if gpu.props.inforom_valid
                    && gpu.props.inforom_img_version[0] != 0
                    && params.len() >= 16
                {
                    let mut i = 0usize;
                    while i < 16 {
                        params[i] = gpu.props.inforom_img_version[i];
                        i += 1;
                    }
                    status::OK
                } else {
                    crate::rmapi::nvml_ctrl::gpu_inforom_image_version(params)
                }
            }
            CMD_GPU_VALIDATE_INFOROM => status::OK,
            CMD_GPU_GET_FABRIC_PROBE_STATE => {
                clear(params);
                status::OK
            }
            // Tesla P100 PCIe 16 GB: the chip SKU from its VBIOS ("15F8-892-A1"), not GV100's
            // "896". Other chips, and a P100 whose SKU was not read, keep the answer below.
            CMD_GPU_GET_PART_NUMBER
                if gpu.is_gp100()
                    && gpu.pci_device_id >> 16 == 0x15f8
                    && gpu.vbios_chip_sku[0] != 0 =>
            {
                crate::rmapi::nvml_ctrl::gpu_part_number_with_sku(
                    0x15f8,
                    gpu.vbios_chip_sku,
                    params,
                )
            }
            CMD_GPU_GET_PART_NUMBER => {
                let dev_id = (gpu.pci_device_id >> 16) as u16;
                let dev_id = if dev_id != 0 { dev_id } else { 0x1db5 };
                crate::rmapi::nvml_ctrl::gpu_part_number(dev_id, params)
            }
            CMD_FB_GET_OFFLINED_PAGES | CMD_NVLINK_GET_PLATFORM_INFO => {
                clear(params);
                status::OK
            }
            CMD_ECC_GET_AGGREGATE_ERROR_COUNTS => {
                crate::rmapi::nvml_ctrl::ecc_aggregate_error_counts_with_dram(
                    gpu.ecc_enabled,
                    gpu.live_ecc_dram_sbe,
                    gpu.live_ecc_dram_dbe,
                    params,
                )
            }
            CMD_ECC_GET_DETAILED_ERROR_COUNTS => {
                crate::rmapi::nvml_ctrl::ecc_detailed_error_counts_with_dram(
                    gpu.ecc_enabled,
                    &gpu.live_ecc_per_fbpa_sbe,
                    &gpu.live_ecc_per_fbpa_dbe,
                    params,
                )
            }
            // GP100: no thermal policy (the GV100 table gives "GPU/Memory Max Operating Temp"
            // 83/85 C; stock 580.178.04 shows N/A for both on a Tesla P100 [O]) and only the two
            // GPU thermal channels, no memory channel.
            CMD_THERMAL_POLICY_GET_INFO | CMD_THERMAL_POLICY_GET_CONTROL if gpu.is_gp100() => {
                status::NOT_SUPPORTED
            }
            CMD_THERMAL_CHANNEL_GET_INFO if gpu.is_gp100() => {
                crate::rmapi::nvml_ctrl::thermal_channel_info_gp100(params)
            }
            CMD_THERMAL_POLICY_GET_INFO => crate::rmapi::nvml_ctrl::thermal_policy_info(params),
            CMD_THERMAL_POLICY_GET_CONTROL => {
                crate::rmapi::nvml_ctrl::thermal_policy_control(params)
            }
            CMD_THERMAL_DEVICE_GET_INFO => crate::rmapi::nvml_ctrl::thermal_device_info(params),
            CMD_THERMAL_CHANNEL_GET_INFO => crate::rmapi::nvml_ctrl::thermal_channel_info(params),
            CMD_THERMAL_CHANNEL_GET_STATUS => {
                crate::rmapi::nvml_ctrl::thermal_channel_status(gpu.temp_celsius, params)
            }
            CMD_THERMAL_EVENT_STATS => crate::rmapi::nvml_ctrl::thermal_event_stats(params),
            CMD_THERMAL_EVENT_TEMP => crate::rmapi::nvml_ctrl::thermal_event_temp(params),
            // GP100: stock's clock domain list and the tables NVML reads by its order (the
            // doubled domains of `0x20809064`), `nvml_ctrl::clk_domains_info_gp100` [O].
            CMD_CLK_DOMAINS_GET_INFO if gpu.is_gp100() => {
                crate::rmapi::nvml_ctrl::clk_domains_info_gp100(params)
            }
            CMD_CLK_DOMAINS_GET_INFO => crate::rmapi::nvml_ctrl::clk_domains_info(params),
            CMD_PERF_GET_PERF_DECREASE_INFO_A014 => {
                crate::rmapi::nvml_ctrl::perf_get_perf_decrease_info_a014(params)
            }
            CMD_PERF_GET_PSTATES20_BOOST => crate::rmapi::nvml_ctrl::perf_pstates20_boost(params),
            CMD_PERF_GET_CLOCKS_THROTTLE_REASONS_COUNTERS => {
                crate::rmapi::nvml_ctrl::perf_clocks_throttle_reasons_counters(params)
            }
            CMD_PERF_VPSTATES_GET_INFO if gpu.is_gp100() => {
                crate::rmapi::nvml_ctrl::perf_vpstates_info_gp100(params)
            }
            CMD_PERF_VPSTATES_GET_CONTROL if gpu.is_gp100() => {
                crate::rmapi::nvml_ctrl::perf_vpstates_control_gp100(params)
            }
            CMD_PERF_PSTATES_GET_INFO if gpu.is_gp100() => {
                crate::rmapi::nvml_ctrl::perf_pstates_info_gp100(params)
            }
            CMD_PERF_PSTATES_GET_STATUS if gpu.is_gp100() => {
                crate::rmapi::nvml_ctrl::perf_pstates_status_gp100(params)
            }
            CMD_PERF_VPSTATES_GET_INFO => crate::rmapi::nvml_ctrl::perf_vpstates_info(params),
            CMD_PERF_VPSTATES_GET_CONTROL => crate::rmapi::nvml_ctrl::perf_vpstates_control(params),
            CMD_PERF_PSTATES_GET_INFO => crate::rmapi::nvml_ctrl::perf_pstates_info(params),
            CMD_PERF_PSTATES_GET_STATUS => crate::rmapi::nvml_ctrl::perf_pstates_status(params),
            CMD_PMGR_PWR_MONITOR_GET_INFO => crate::rmapi::nvml_ctrl::pmgr_pwr_monitor_info(params),
            CMD_PMGR_PWR_MONITOR_GET_STATUS => {
                crate::rmapi::nvml_ctrl::pmgr_pwr_monitor_status_with_mw(gpu.live_power_mw, params)
            }
            CMD_PMGR_PWR_POLICY_GET_INFO => {
                let limits = gpu.pwr_limits();
                crate::rmapi::nvml_ctrl::pmgr_pwr_policy_info_for_limits(limits, params)
            }
            CMD_PMGR_PWR_POLICY_GET_CONTROL => {
                let limits = gpu.pwr_limits();
                crate::rmapi::nvml_ctrl::pmgr_pwr_policy_control_for_limits(
                    limits,
                    gpu.power_limit_mw,
                    params,
                )
            }
            CMD_PMGR_PWR_POLICY_IDX_LIMIT_ARB_INPUT_GET_CLIENT => {
                let limits = gpu.pwr_limits();
                crate::rmapi::nvml_ctrl::pmgr_pwr_policy_limit_arb_input_get_for_limits(
                    limits,
                    gpu.power_limit_mw,
                    params,
                )
            }
            CMD_PMGR_PWR_POLICY_IDX_LIMIT_ARB_INPUT_GET => {
                let limits = gpu.pwr_limits();
                crate::rmapi::nvml_ctrl::pmgr_pwr_policy_limit_get_for_limits(
                    limits,
                    gpu.power_limit_mw,
                    params,
                )
            }
            // On GSP-RM GPUs stock sends 0x2080e61e to GSP-RM (flags 0x44) and never applies or
            // stores the limit in the kernel. When the route is not taken here, refuse it rather
            // than accept it against the local (pre-GSP) bounds.
            CMD_PMGR_PWR_POLICY_IDX_LIMIT_ARB_INPUT_SET if gpu.uses_gsp_rm() => {
                status::NOT_SUPPORTED
            }
            CMD_PMGR_PWR_POLICY_IDX_LIMIT_ARB_INPUT_SET => {
                let limits = gpu.pwr_limits();
                crate::rmapi::nvml_ctrl::pmgr_pwr_policy_limit_arb_input_set_for_limits(
                    limits,
                    &mut gpu.power_limit_mw,
                    params,
                )
            }
            // On GSP-RM GPUs stock forwards 0x2080e0af to GSP-RM; on Pre-GSP GPUs only GV100
            // has a live P0/P8 GPC NAFLL clock governor that enforces locked clocks.
            CMD_PERF_LIMITS_SET_STATUS_V2 if gpu.uses_gsp_rm() || !gpu.is_gv100() => {
                status::NOT_SUPPORTED
            }
            CMD_PERF_LIMITS_SET_STATUS_V2 => crate::rmapi::nvml_ctrl::perf_limits_set_status_v2(
                &mut gpu.locked_gpc_range,
                params,
            ),
            CMD_INFOROM_BBX_GET_FLUSH_INFO => NvStatus(0x55),
            CMD_GR_ECC_GET_ERRORS => {
                clear(params);
                status::OK
            }
            CMD_FB_ECC_GET_ERRORS => crate::rmapi::nvml_ctrl::fb_ecc_get_errors_with_dram(
                gpu.ecc_enabled,
                &gpu.live_ecc_per_fbpa_sbe,
                &gpu.live_ecc_per_fbpa_dbe,
                params,
            ),
            CMD_FB_INFO_V1 | CMD_FB_INFO_V2 => dispatch_fb_info(
                gpu,
                &mut self.classes.memory,
                self.os,
                self.engine,
                entry.gpu_id,
                method.id,
                params,
                self.nested,
            ),
            CMD_GPU_GID_INFO => gpu_gid_info(entry.gpu_id, gpu, params),
            // 0x20800195 `_nv057789rm` [D]: compute policy config (version 1, policy 0).
            CMD_GPU_COMPUTE_POLICY => {
                clear(params);
                put(params, 0, 1);
                status::OK
            }
            // 0x801909 `_nv022243rm` [D]: per-device CUDA limit refcount.
            CMD_PERF_SET_CUDA_LIMIT => {
                if params[0] == 0 {
                    if gpu.props.cuda_limit_refs == 0 {
                        return NvStatus(0x3f);
                    }
                    gpu.props.cuda_limit_refs -= 1;
                } else {
                    gpu.props.cuda_limit_refs = gpu.props.cuda_limit_refs.saturating_add(1);
                }
                status::OK
            }
            CMD_PERF_BOOST => status::OK,
            CMD_DEBUG_SET_EXCEPTION_MASK => {
                gpu.props.hwpm.sm_debugger_attached = true;
                status::OK
            }
            0x83de_0301 => {
                gpu.props.hwpm.sm_debugger_attached = true;
                gpu.props.hwpm.sm_stop_on_any_warp = true;
                status::OK
            }
            0x83de_0302 => {
                gpu.props.hwpm.sm_stop_on_any_warp = false;
                status::OK
            }
            0x83de_0307 => {
                if params.len() < 4 {
                    status::INVALID_PARAM_STRUCT
                } else {
                    gpu.props.hwpm.sm_debugger_attached = get(params, 0) != 0;
                    status::OK
                }
            }
            0x83de_0308 => {
                if params.len() < 4 {
                    status::INVALID_PARAM_STRUCT
                } else {
                    put(params, 0, u32::from(gpu.props.hwpm.sm_debugger_attached));
                    status::OK
                }
            }
            // 0x83de030c `_nv042288rm` -> `_nv056718rm` -> `_nv016059rm` -> `_nv041130rm`:
            // NV83DE_CTRL_CMD_DEBUG_READ_ALL_SM_ERROR_STATES (4824 = 0x12d8 bytes).
            CMD_DEBUG_READ_ALL_SM_ERROR_STATES => {
                if params.len() < 0x12d8 {
                    return status::INVALID_ARGUMENT;
                }
                let num_sms = u32::from_le_bytes([params[4], params[5], params[6], params[7]]);
                if num_sms > 100 {
                    return status::INVALID_ARGUMENT;
                }
                if num_sms == 0 {
                    return status::OK;
                }
                clear(&mut params[8..0x12c8]);
                if gpu.props.last_mmu_fault_valid {
                    let info = gpu.props.last_mmu_fault_info;
                    put(params, 0x12c8, info);
                    put(params, 0x12cc, 1);
                    put(params, 0x12d0, info);
                } else {
                    put(params, 0x12c8, 0);
                    put(params, 0x12cc, 0);
                    put(params, 0x12d0, 0);
                }
                status::OK
            }
            CMD_GPU_ECC_STATUS => {
                clear(params);
                // 580.178.04 `_nv031075rm` (Subdevice+0x2a8 -> `_nv057872rm` on a
                // monolithic pre-GSP RM, RM variant index 2), physical GPUs only: for a VF
                // (index 0) `_nv006046rm` installs `_nv057873rm` in that slot instead, which
                // answers from a cached copy and never reads the VBIOS gate [D]:
                // - at +0x79a, with OBJVBIOS+0x2c2 set and bit 0 of OBJVBIOS+0x53c clear, it
                //   tests GPU+0x90e, then GPU+0x4de2 (+0x89a); with both clear it returns
                //   NV_ERR_NOT_SUPPORTED (+0x8b6), with either set it leaves the gate
                //   (`jne +0x7ac`) [D];
                // - before that (+0x767), when no unit record is enabled it returns
                //   NV_ERR_NOT_SUPPORTED if GPU+0x22e0 is null or the InfoROM object 0xf
                //   lookup (`_nv037256rm`) fails [D]. That path is not modelled here: a board
                //   with ECC off and no gate still gets the all-zero OK reply below.
                // GSP-RM is asked first (gsp_route::pre). This local fallback
                // runs only when GSP-RM itself returned NOT_SUPPORTED, so
                // `ecc_enabled` here is the pre-GSP/fallback signal, not a
                // default for a live GSP reply. A GSP reply carrying enabled
                // units never reaches this branch.
                if !gpu.props.is_virtual
                    && !gpu.props.simulation[3]
                    && !gpu.props.simulation[4]
                    && (gpu.vbios_ecc_capable == Some(false) || !gpu.ecc_enabled)
                {
                    // No ECC unit record is enabled (or the VBIOS gate says the
                    // board is not ECC-capable): stock answers NOT_SUPPORTED
                    // before filling any unit status. This is the GA10x consumer
                    // reply too, not just the pre-GSP path.
                    return status::NOT_SUPPORTED;
                }
                let p100_pcie_16gb = gpu.is_gp100() && gpu.pci_device_id >> 16 == 0x15f8;
                if gpu.ecc_enabled && p100_pcie_16gb && params.len() >= 0x144 {
                    // Tesla P100 PCIe 16 GB (10de:15f8): stock 580.178.04 flags the unit
                    // records 0, 1, 3, 7 and 8 (offsets 0x00, 0x28, 0x78, 0x118, 0x140) and
                    // leaves every other record and all counts 0 [O]. Other GP100 boards
                    // (not observed) keep the list below.
                    for &off in &[0x00usize, 0x28, 0x78, 0x118, 0x140] {
                        put(params, off, 0x0001_0101);
                    }
                } else if gpu.ecc_enabled && params.len() >= 0xf4 {
                    // NV2080_CTRL_GPU_QUERY_ECC_UNIT_STATUS: enabled(1), scrubComplete(1), supported(1)
                    // for units 0 (FBPA), 1 (L2), 3 (L1), 4 (RF), 5 (CBU), 6 (TEX), matching 580.178.04.
                    for &off in &[0x00usize, 0x28, 0x78, 0xa0, 0xc8, 0xf0] {
                        put(params, off, 0x0001_0101);
                    }
                }
                status::OK
            }
            // 0x20803001 `_nv057428rm` -> Subdevice+0x1d0 (`_nv057429rm` on PF_MONOLITHIC,
            // `_nv006046rm`) -> `_nv047202rm` [A]: no KernelNvlink child, no link masks.
            // VF gets `_nv057430rm` instead (not modelled here: prior path).
            CMD_NVLINK_CAPS if physical_pre_gsp_without_kernel_nvlink(gpu) => {
                crate::gpu::nvlink::encode_caps_without_kernel_nvlink(params)
            }
            // 0x20803002 `_nv057433rm` [A]: same gate (GPU+0x2320), bare-metal branch only
            // (GPU+0xe00 clear), #371. Only the 580 layout (13,344 B) is derived; the R620
            // 27,704-byte block keeps the prior path.
            CMD_NVLINK_STATUS
                if physical_pre_gsp_without_kernel_nvlink(gpu)
                    && params.len() == crate::gpu::nvlink::STATUS_PARAMS_BYTES_580 =>
            {
                crate::gpu::nvlink::encode_status_without_kernel_nvlink(params)
            }
            // Tesla P100 PCIe 16 GB: no enabled link, as stock 580.178.04 answers on that
            // board [O]. 580 layout only.
            CMD_NVLINK_STATUS
                if is_gp100_pcie_16gb(gpu)
                    && params.len() == crate::gpu::nvlink::STATUS_PARAMS_BYTES_580 =>
            {
                crate::gpu::nvlink::encode_status_no_enabled_links(params)
            }
            CMD_NVLINK_CAPS => {
                let profile = crate::gpu::nvlink::NvlinkProfile::for_family(
                    crate::gpu::chip_arch::ArchFamily::Volta,
                );
                let link_mask = (1u64 << profile.max_links) - 1;
                crate::gpu::nvlink::encode_caps(profile, link_mask, link_mask, params)
            }
            CMD_NVLINK_STATUS => {
                let local_pci = gpu.pci_device_id;
                let links = gpu.nvlink_links;
                let mut remote_pcis = [local_pci; 6];
                for (i, link) in links.iter().enumerate() {
                    if link.active && link.remote_gpu_id != 0 {
                        if let Some(rf) = self.gpus.facts_mut(link.remote_gpu_id) {
                            if rf.pci_device_id != 0 {
                                remote_pcis[i] = rf.pci_device_id;
                            }
                        }
                    }
                }
                let st = crate::gpu::nvlink::encode_status_gv100_with_pci(
                    entry.gpu_id,
                    local_pci,
                    &links,
                    &remote_pcis,
                    params,
                );
                if st == status::OK
                    && params.len() == crate::rmapi::r620_translate::SIZE_595_NVLINK_STATUS
                {
                    let mut i = links.len();
                    while i > 0 {
                        i -= 1;
                        let src = 0x20 + i * 208;
                        let dst = 0x20 + i * 216;
                        if i > 0 {
                            crate::le::idx::copy_within(params, src, 208, dst);
                        }
                        crate::le::idx::zero(&mut params[dst + 208..dst + 216]);
                    }
                }
                st
            }
            // 0x20809001 `_nv057541rm` [A][O]: NV2080_CTRL_CMD_CLK_GET_DOMAINS (8 bytes).
            CMD_CLK_GET_DOMAINS => {
                if params.len() < 8 {
                    return NvStatus(0x3a);
                }
                let dom_type = get(params, 4);
                let mask = match dom_type {
                    _ if gpu.is_gp100() => gp100_clock_domains(dom_type),
                    0 => 0x003c_0037, // ALL
                    1 => 0x0038_0037, // PROGRAMMABLE_ONLY
                    _ => 0,
                };
                put(params, 0, mask);
                status::OK
            }
            // 0x20809004 `_nv057542rm` [A][O]: NV2080_CTRL_CMD_CLK_GET_INFO_V2 (1544 bytes = 8 + 32*48).
            CMD_CLK_GET_INFO_V2 => {
                if params.len() < 8 {
                    return NvStatus(0x3a);
                }
                let count = get(params, 4) as usize;
                put(params, 0, 0);
                if count == 0 || count > 31 || 8 + count * 48 > params.len() {
                    return NvStatus(0x3a);
                }
                if count == 1 && get(params, 12) == 0x0000_0010 && gpu.live_mclk_khz == 0 {
                    return status::NOT_SUPPORTED;
                }
                for i in 0..count {
                    let base = 8 + i * 48;
                    let dom = get(params, base + 4);
                    let doubled = gp100_doubled_clock_khz(gpu, dom).filter(|_| gpu.is_gp100());
                    // Stock `_nv057542rm` (`0x188eb0..0x188ebb`) writes the domain frequency to
                    // actualFreq (+0x08), targetFreq (+0x0c), and resultFreq (+0x14). On pre-Volta
                    // GPUs libnvidia-ml (`0x10fd93..0x10fde7`) computes
                    // `(targetFreq * resultFreq) / actualFreq`, so leaving +0x14 zero yields 0 MHz.
                    let (flags, freq, src) = match dom {
                        _ if doubled.is_some() => (0x0, doubled.unwrap_or(0), 0x00),
                        0x0000_0001 => (0x0, gpu.live_gpc_khz, 0x00), // GPCCLK
                        0x0000_0002 => (0x0, gpu.live_xbar_khz, 0x00), // XBARCLK
                        0x0000_0004 => (0x0, gpu.live_sys_khz, 0x00), // SYSCLK
                        0x0000_0010 => (0x5, gpu.live_mclk_khz, 0x0b), // MCLK
                        0x0000_0020 => (0x0, 0x0008_b678, 0x15),      // HOSTCLK 571 MHz
                        0x0004_0000 => (0x8, 0x0001_a5e0, 0x11),      // UTILSCLK 108 MHz
                        0x0008_0000 => (0x8, 0x0008_3d60, 0x07),      // PWRCLK 540 MHz
                        0x0010_0000 => (0x0, gpu.live_nvd_khz, 0x00), // NVDCLK
                        0x0020_0000 => {
                            let pcie_gen = gpu
                                .pcie_link_caps
                                .and_then(|c| {
                                    let g = (c.gpu_ctrl_status >> 16) & 0xf;
                                    (1..=6).contains(&g).then_some(g)
                                })
                                .unwrap_or(3);
                            (0x0, pcie_gen, 0x00) // PCIEGENCLK
                        }
                        _ => (0, 0, 0),
                    };
                    put(params, base, flags);
                    put(params, base + 0x08, freq);
                    put(params, base + 0x0c, freq);
                    put(params, base + 0x10, src);
                    put(params, base + 0x14, freq);
                }
                status::OK
            }
            // 0x20809009 `_nv057549rm` [A][O]: public clock domain mask (0xd = GRAPHICS|MEMORY|VIDEO).
            CMD_CLK_GET_PUBLIC_DOMAINS => {
                clear(params);
                if params.len() >= 8 {
                    put(params, 4, 0xd);
                }
                status::OK
            }
            // 0x20809064 `_nv057548rm` [A][O]: public -> internal clock domain mapping table (520 bytes).
            CMD_CLK_GET_PUBLIC_DOMAIN_INFO => {
                if params.len() < 8 {
                    return NvStatus(0x3a);
                }
                let count = get(params, 4) as usize;
                put(params, 0, 0);
                if count == 0 || count > 32 || 8 + count * 16 > params.len() {
                    return NvStatus(0x3a);
                }
                for i in 0..count {
                    let base = 8 + i * 16;
                    let pub_dom = get(params, base);
                    let gp100 = gp100_public_clock_domain(pub_dom).filter(|_| gpu.is_gp100());
                    let (clk_dom, flags, pct) = match pub_dom {
                        _ if gp100.is_some() => gp100.unwrap_or((0, 0, 0)),
                        0x1 => (0x0000_0001, 1, 100), // GRAPHICS -> GPCCLK
                        0x4 => (0x0000_0010, 1, 100), // MEMORY -> MCLK
                        0x8 => (0x0010_0000, 1, 100), // VIDEO -> NVDCLK
                        _ => (0, 0, 0),
                    };
                    put(params, base + 4, clk_dom);
                    put(params, base + 8, flags);
                    put(params, base + 12, pct);
                }
                status::OK
            }
            // 0x2080a001 `_nv058424rm` [A][O]: NV2080_CTRL_CMD_PERF_GET_PSTATES_INFO (16 bytes).
            CMD_PERF_GET_PSTATES_INFO => {
                if params.len() < 16 {
                    return NvStatus(0x3a);
                }
                put(params, 0, 0x1); // flags: PSTATES_ENABLED
                put(params, 4, 0x1); // pstates: P0
                put(params, 8, 0x2); // numClkDomains = popcount(0x11)
                put(params, 12, 0x11); // perfClkDomains: GPCCLK | MCLK
                status::OK
            }
            // 0x2080a026 `_nv058431rm` [A][O]: NV2080_CTRL_CMD_PERF_GET_VIRTUAL_PSTATE_INFO (532 bytes).
            CMD_PERF_GET_VIRTUAL_PSTATE_INFO => {
                if params.len() < 20 {
                    return NvStatus(0x3a);
                }
                let count = get(params, 16) as usize;
                if count > 32 || 20 + count * 16 > params.len() {
                    return status::INVALID_ARGUMENT;
                }
                let vp = get(params, 0);
                let idx: u8 = match vp {
                    0 => params[4],
                    0x0000_0200 => 0, // MID_POINT / NOMINAL
                    0x0001_0000 => 1, // CUDA_MAX (arch boost clock)
                    0x0000_0800 => 2, // FULL_DEFLECTION / BASE (arch base clock)
                    0x0000_0400 => 3, // INFLECTION0 / BOOST (VBIOS TURBO_BOOST clock)
                    0x0000_0001 | 0x0000_0002 | 0x0000_0004 | 0x0000_0008 | 0x0000_0010
                    | 0x0000_0020 | 0x0000_0040 | 0x0000_0080 | 0x0000_0100 | 0x0000_1000
                    | 0x0000_2000 | 0x0000_4000 | 0x0000_8000 | 0x0002_0000 | 0x0004_0000
                    | 0x0008_0000 | 0x0010_0000 | 0x0020_0000 | 0x0040_0000 | 0x0080_0000 => {
                        return status::NOT_SUPPORTED;
                    }
                    _ => return status::INVALID_ARGUMENT,
                };
                if idx >= 4 {
                    return status::NOT_SUPPORTED;
                }
                if vp != 0 {
                    params[4] = idx;
                }
                let orig_flag = get(params, 8) & 0x1000_0000;
                put(params, 8, 0x4 | orig_flag);
                put(params, 12, 0x1); // P0

                // A zero clock in a parsed VBIOS entry means this VBIOS did not provide that
                // field (Maxwell's P-state 4.0 and Virtual P-state 1.0 tables give only the memory
                // and boost clocks), so each one falls back to its architecture default.
                let (d_base, d_boost, _) = GpuFacts::arch_clock_defaults(gpu.boot0);
                let or = |v: u32, default: u32| if v != 0 { v } else { default };
                let (base_gpc_khz, boost_gpc_khz, cuda_max_gpc_khz) =
                    gpu.vbios_clocks.map_or((d_base, d_boost, d_boost), |c| {
                        (
                            or(c.base_gpc_khz, d_base),
                            or(c.boost_gpc_khz, d_boost),
                            or(c.cuda_max_gpc_khz, d_boost),
                        )
                    });
                let gpc_khz = match idx {
                    1 => cuda_max_gpc_khz,
                    3 => boost_gpc_khz,
                    _ => base_gpc_khz,
                };
                // Virtual P-state P0/CUDA_MAX reports the P0 maximum MCLK rather than an idle P8
                // clock (e.g. 405 MHz on GP102 GDDR5X, #631), while still reflecting P0 overclocks
                // above the VBIOS/arch baseline (e.g. GV100 HBM2 at 1107 MHz vs 877.5 MHz stock).
                // Before a live hardware sample arrives, do not let the arch seed override a lower
                // VBIOS P0 MCLK rating.
                let mclk_khz = gpu.vp_mclk_khz();
                for i in 0..count {
                    let base = 20 + i * 16;
                    let dom = get(params, base);
                    // GP100: a CUDA program start asks the domain `0x20809064` names for
                    // graphics (GPC2CLK) and reports half of it as the clock rate (stock:
                    // 2657000 kHz, clock rate 1328500) [O]; twice GPCCLK keeps that rate.
                    let freq = match dom {
                        GP100_GPC2CLK if gpu.is_gp100() => gpc_khz.saturating_mul(2),
                        0x0000_0001 => gpc_khz,  // GPCCLK
                        0x0000_0010 => mclk_khz, // MCLK
                        _ => 0,
                    };
                    put(params, base + 4, 0);
                    put(params, base + 8, freq);
                    put(params, base + 12, 0);
                }
                status::OK
            }
            // 0x2080a084 `_nv058403rm` [A][O]: perf P-state / boost capabilities (4 bytes).
            CMD_PERF_GET_CAPS => {
                if params.len() < 4 {
                    return NvStatus(0x3a);
                }
                put(params, 0, 0x0100_0001);
                status::OK
            }
            // 0x2080a009 `_nv058386rm` [A][O]: current P-state index (4 bytes; 0 = P0).
            CMD_PERF_GET_CURRENT_PSTATE_INDEX => {
                if params.len() < 4 {
                    return NvStatus(0x3a);
                }
                put(params, 0, 0x0);
                status::OK
            }
            // 0x2080a020 `_nv058384rm` [A][O]: perf power-state caps (4 bytes; 0x3 on GV100).
            CMD_PERF_GET_POWERSTATE_CAPS => {
                if params.len() < 4 {
                    return NvStatus(0x3a);
                }
                put(params, 0, 0x3);
                status::OK
            }
            // 0x20801315 `_nv057665rm` [A]: NV2080_CTRL_CMD_FB_GET_GPU_CACHE_INFO (16 bytes).
            CMD_FB_GET_GPU_CACHE_INFO => {
                if params.len() < 16 {
                    return NvStatus(0x3a);
                }
                put(params, 0, 0);
                put(params, 4, 1); // L2 cache enabled
                put(params, 8, 0); // L2 bypass disabled
                put(params, 12, 0);
                status::OK
            }
            // 0x20802068 `_nv058388rm` [A][O]: NV2080_CTRL_CMD_PERF_GET_CURRENT_PSTATE
            // (4 bytes; 0x1 = P0, 0x100 = P8 when the idle P8 governor is in LowPower or live
            // GPC clock is strictly below the 555 MHz GV100 P0 boot floor).
            CMD_PERF_GET_CURRENT_PSTATE => perf_get_current_pstate(gpu, params),
            // 0x20802069 `_nv058425rm` [A]: GPU (1) or FB (2) utilization %.
            CMD_PERF_GET_UTILIZATION => {
                if params.len() < 8 {
                    return NvStatus(0x3a);
                }
                let domain = get(params, 0);
                if crate::gpu::thermal_power::utilization_internal_domain(domain).is_none() {
                    return status::NOT_SUPPORTED;
                }
                let pct = if domain == 2 {
                    gpu.live_mem_util_pct
                } else {
                    gpu.live_gpu_util_pct
                };
                put(
                    params,
                    4,
                    crate::gpu::thermal_power::clamp_utilization_pct(pct),
                );
                status::OK
            }
            CMD_CE_ALL_CAPS if let Some(topology) = gpu.gp104_topology => {
                let Some(reply) = params.get_mut(..136) else {
                    return status::INVALID_PARAM_STRUCT;
                };
                // Stock reads 0x104034 for each present CE. Publish after all reads succeed.
                let mut caps = [0u8; 12];
                for (instance, slot) in caps.as_chunks_mut::<2>().0.iter_mut().enumerate() {
                    if topology.present & (1 << instance) != 0 {
                        let Some(config) = self
                            .os
                            .gp104_ce_config(entry.gpu_id)
                            .filter(|&word| !kernel_ce::register_unreadable(word))
                        else {
                            return status::NOT_SUPPORTED;
                        };
                        slot.copy_from_slice(&topology.caps(instance as u32, config).to_le_bytes());
                    }
                }
                clear(&mut reply[caps.len()..]);
                reply[..caps.len()].copy_from_slice(&caps);
                reply[0x80] = topology.present;
                status::OK
            }
            ctrl_ext3::CMD_CE_2A02 if gpu.ce == CeState::Invalidated => status::INVALID_STATE,
            ctrl_ext3::CMD_CE_2A02 if let CeState::Loaded(mapping) = gpu.ce => {
                if params.len() < 8 {
                    return status::INVALID_ARGUMENT;
                }
                let eng = get(params, 0);
                if !(9..29).contains(&eng) {
                    return status::INVALID_ARGUMENT;
                }
                let lce = (eng - 9) as usize;
                let mask = mapping.pce_mask_for_lce(lce);
                if mask == 0 {
                    return status::NOT_SUPPORTED;
                }
                put(params, 4, mask);
                status::OK
            }
            CMD_CE_ALL_CAPS => match gpu.ce {
                CeState::Loaded(mapping) => ce_all_caps_for_gpu(
                    gpu.arch(),
                    gpu.pci_device_id,
                    gpu.active_nvlink_mask,
                    &mapping,
                    params,
                ),
                CeState::Unknown => match CeMapping::default_for_arch(gpu.arch()) {
                    Some(mapping) => ce_all_caps_for_gpu(
                        gpu.arch(),
                        gpu.pci_device_id,
                        gpu.active_nvlink_mask,
                        &mapping,
                        params,
                    ),
                    None => status::NOT_SUPPORTED,
                },
                CeState::NotLoaded => status::NOT_SUPPORTED,
                CeState::Invalidated => status::INVALID_STATE,
            },
            // 0x20800406 `_nv058659rm` [A]: NV2080_CTRL_CMD_TIMER_GET_GPU_CPU_TIME_CORRELATION_INFO
            // (264 bytes). `source` at +0 (u8), `count` at +1 (u8 <= 16), pairs `(cpu, gpu)` at
            // +0x08 + 16*i and +0x10 + 16*i.
            CMD_TIMER_GET_GPU_CPU_TIME_CORRELATION_INFO => {
                if params.len() < 264 {
                    return status::INVALID_PARAM_STRUCT;
                }
                let source = params[0];
                let count = params[1];
                if count > 16 {
                    return status::INVALID_ARGUMENT;
                }
                if (source >> 4) == 1 {
                    return status::NOT_SUPPORTED;
                }
                if (source >> 4) != 0 {
                    return status::INVALID_ARGUMENT;
                }
                match source {
                    1 | 2 => {
                        clear(&mut params[8..8 + 16 * usize::from(count)]);
                        status::OK
                    }
                    3 => {
                        clear(&mut params[8..24]);
                        status::OK
                    }
                    _ => status::NOT_SUPPORTED,
                }
            }
            // 0x2080016d `_nv057828rm` [A]: NV2080_CTRL_CMD_GPU_GET_ENCODER_STATS (12 bytes).
            // 0x2080017b `_nv057830rm` [A]: NV2080_CTRL_CMD_GPU_GET_FBC_STATS (12 bytes).
            CMD_GPU_GET_ENCODER_STATS | CMD_GPU_GET_FBC_STATS => {
                if params.len() < 12 {
                    return status::INVALID_PARAM_STRUCT;
                }
                put(params, 0, 0);
                put(params, 4, 0);
                put(params, 8, 0);
                status::OK
            }
            // 0x20801813 `_nv057449rm` [A]: NV2080_CTRL_CMD_BUS_GET_PCIE_ERROR_COUNTERS (76 bytes).
            CMD_BUS_GET_PCIE_ERROR_COUNTERS => {
                if params.len() < 76 {
                    return status::INVALID_PARAM_STRUCT;
                }
                for b in &mut params[4..76] {
                    *b = core::hint::black_box(0);
                }
                status::OK
            }
            // 0x20801819 `_nv057451rm` [A]: NV2080_CTRL_CMD_BUS_GET_PCIE_THROUGHPUT (32 bytes).
            CMD_BUS_GET_PCIE_THROUGHPUT => {
                if params.len() < 32 {
                    return status::INVALID_PARAM_STRUCT;
                }
                for b in &mut params[4..32] {
                    *b = core::hint::black_box(0);
                }
                status::OK
            }
            // 0x20802087 `_nv058428rm` [A]: NV2080_CTRL_CMD_PERF_GET_ENGINE_UTILIZATION (12 bytes).
            CMD_PERF_GET_ENGINE_UTILIZATION => {
                if params.len() < 12 {
                    return status::INVALID_PARAM_STRUCT;
                }
                let engine = get(params, 0);
                let pct = if engine == 0 {
                    gpu.live_gpu_util_pct.min(100)
                } else {
                    0
                };
                put(params, 4, pct);
                put(params, 8, 166_667);
                status::OK
            }
            // 0x2080a080 `_nv058498rm` [A]: NV2080_CTRL_CMD_PERF_GET_CURRENT_CLOCKS_THROTTLE_REASONS (52 bytes).
            CMD_PERF_GET_CURRENT_CLOCKS_THROTTLE_REASONS => {
                crate::rmapi::nvml_ctrl::perf_current_clocks_throttle_reasons(params)
            }
            // 0x2080a097 `_nv058409rm` [A]: NV2080_CTRL_CMD_PERF_GET_UTILIZATION_V2 (1168 bytes).
            CMD_PERF_GET_UTILIZATION_V2 => {
                if params.len() < 1168 {
                    return status::INVALID_PARAM_STRUCT;
                }
                let num_domains = get(params, 0) as usize;
                let num_clk_samples = get(params, 0x204) as usize;
                if num_domains == 0 || num_domains > 32 || num_clk_samples > 32 {
                    return status::INVALID_ARGUMENT;
                }
                // GP100: nvidia-smi 580.178.04 asks a Tesla P100 for utilization.gpu as domain
                // 0x1000 (and utilization.memory as 0x10). Stock answers it with the GPU
                // utilization, two more words per domain and its own tail [O].
                let gp100 = gpu.is_gp100();
                for i in 0..num_domains {
                    let dom = get(params, 4 + 16 * i);
                    let pct = match dom {
                        0x1 => gpu.live_gpu_util_pct.min(100),
                        0x10 => gpu.live_mem_util_pct.min(100),
                        0x1000 if gp100 => gpu.live_gpu_util_pct.min(100),
                        0x20 | 0x1000 | 0x10_0000 => 0,
                        _ => return status::INVALID_ARGUMENT,
                    };
                    put(params, 8 + 16 * i, pct);
                    if let Some((first, second)) = gp100_utilization_v2_extra(dom).filter(|_| gp100)
                    {
                        put(params, 12 + 16 * i, first);
                        put(params, 16 + 16 * i, second);
                    }
                }
                if gp100 {
                    put(params, 0x488, 167_000); // samplingPeriodUs
                    put(params, 0x48c, 0); // bValid
                } else {
                    put(params, 0x488, 166_667); // samplingPeriodUs
                    put(params, 0x48c, 1); // bValid
                }
                status::OK
            }
            // 0x20800513 `_nv058657rm` [A]: NV2080_CTRL_CMD_THERMAL_SYSTEM_EXECUTE_V2 (1432 bytes).
            CMD_THERMAL_SYSTEM_EXECUTE_V2 => {
                crate::rmapi::nvml_ctrl::thermal_system_execute_v2(gpu.temp_celsius, params)
            }
            // 0x2080852e `_nv057638rm`: NV2080_CTRL_CMD_FAN_COOLER_GET_INFO (528 B R580 / 1432 B R620).
            ctrl_ext4::CMD_THERM_852E => {
                crate::rmapi::nvml_ctrl::fan_cooler_get_info(gpu.live_fan_pwm_fxp16, params)
            }
            // 0x2080852f `_nv057639rm`: NV2080_CTRL_CMD_FAN_COOLER_GET_STATUS (776 B R580 / 844 B R620).
            ctrl_ext2::CMD_THERM_852F => {
                crate::rmapi::nvml_ctrl::fan_cooler_get_status(gpu.live_fan_pwm_fxp16, params)
            }
            ctrl_ext7::CMD_DEV_1104 | CMD_GR_INFO if gpu.is_gv100() => {
                let Some(entries) = gr_info_list(params, self.nested) else {
                    return status::INVALID_ARGUMENT;
                };
                if !gpu.gv100_gr_static_info_loaded {
                    return status::INVALID_STATE;
                }
                match &gpu.gr_fs {
                    Some(fs) => fill_gr_info(gpu.arch(), fs, entries),
                    None => status::NOT_SUPPORTED,
                }
            }
            CMD_GR_INFO => match &gpu.gr_fs {
                Some(fs) => gr_info_for_arch(gpu.arch(), fs, params, self.nested),
                None => status::NOT_SUPPORTED,
            },
            // On GV100 the live engine is published after GR load and a successful golden save.
            // Attach-time GPC/TPC masks alone do not provide the KernelGraphics static info.
            ctrl_ext3::CMD_DEV_GR_1102 if gpu.is_gv100() => gr_caps_v1(
                params,
                self.nested,
                if gpu.gv100_gr_static_info_loaded {
                    status::OK
                } else {
                    status::INVALID_STATE
                },
                &pre_gsp_gr_caps(None),
            ),
            ctrl_ext5::CMD_DEV_GR_CAPS_V2 | CMD_GR_CAPS_V2 if gpu.is_gv100() => {
                // Device V2 (_nv022236rm) skips the copy if a prior subdevice supplied the table.
                // Subdevice V2 (_nv058160rm) requires static info even in that case.
                let populated = params[0x28] != 0;
                if (method.id == CMD_GR_CAPS_V2 || !populated) && !gpu.gv100_gr_static_info_loaded {
                    status::INVALID_STATE
                } else if populated {
                    status::OK
                } else {
                    gr_caps_v2(&pre_gsp_gr_caps(None), params)
                }
            }
            // Maxwell/Pascal (580.196.07 `_nv022239rm`, `_nv022238rm`, `_nv058167rm` [A]).
            ctrl_ext3::CMD_DEV_GR_1102 | ctrl_ext5::CMD_DEV_GR_CAPS_V2 | CMD_GR_CAPS_V2
                if gpu.maxwell_pascal_chip().is_some() =>
            {
                let caps = pre_gsp_gr_caps(gpu.maxwell_pascal_chip());
                let ready = if gpu.gr_fs.is_some() {
                    status::OK
                } else {
                    status::NOT_SUPPORTED
                };
                if method.id == ctrl_ext3::CMD_DEV_GR_1102 {
                    gr_caps_v1(params, self.nested, ready, &caps)
                } else if ready != status::OK {
                    ready
                } else {
                    gr_caps_v2_pre_gsp(&caps, params)
                }
            }
            // Any other GPU keeps the GV100 table it answered before.
            CMD_GR_CAPS_V2 => match &gpu.gr_fs {
                Some(_) => gr_caps_v2(&pre_gsp_gr_caps(None), params),
                None => status::NOT_SUPPORTED,
            },
            CMD_GR_GLOBAL_SM_ORDER => match &gpu.gr_fs {
                Some(fs) => gr_global_sm_order_for_arch(gpu.arch(), fs, params),
                None => status::NOT_SUPPORTED,
            },
            CMD_GR_SET_CTXSW_PREEMPTION_MODE => {
                let compute_mode = get(params, 12);
                if compute_mode > 2 {
                    status::INVALID_ARGUMENT
                } else {
                    status::OK
                }
            }
            CMD_GPU_NAME_STRING => gpu_name_string(gpu, params),
            CMD_GPU_SHORT_NAME_STRING => {
                gpu_short_name_string_for_gpu(gpu, &gsp_short_name, params)
            }
            // The original device controls return the same table in both ABI layouts.
            ctrl_ext3::CMD_DEV_FB_1301 | CMD_FB_CAPS_V2 => {
                let caps = [0x0b, 0x01, if gpu.props.is_virtual { 0x02 } else { 0x12 }];
                let output = if method.id == CMD_FB_CAPS_V2 {
                    params
                } else {
                    let Some(table) = legacy_caps_table(params, self.nested, caps.len()) else {
                        return status::INVALID_ARGUMENT;
                    };
                    table
                };
                crate::le::idx::copy(output, &caps);
                status::OK
            }
            ctrl_ext3::CMD_DEV_FIFO_1701 => match legacy_caps_table(params, self.nested, 2) {
                Some(table) => ctrl_ext5::fifo_caps_v2(table),
                None => status::INVALID_ARGUMENT,
            },
            // 0x801308 `_nv022261rm` [A]: stores ZBC reference mode (< 4) at Device+0x1dc.
            CMD_FB_SET_ZBC_REFERENCED => {
                if get(params, 0) < 4 {
                    status::OK
                } else {
                    status::INVALID_ARGUMENT
                }
            }
            // 0x20801341 `_nv057683rm` [A]: sets MemorySystem+0x8c49 byte and returns NV_OK.
            CMD_FB_SET_MEMSYS_8C49 => status::OK,
            // 0x20801706 `_nv058223rm` & 0x20801707 `_nv058225rm` [A]: Lpwr+0x275 == 0 on GV100 -> NOT_SUPPORTED.
            CMD_MC_QUERY_POWERGATING_PARAMETER | CMD_MC_SET_POWERGATING_PARAMETER => {
                status::NOT_SUPPORTED
            }
            // 0x2080170c `_nv058217rm` [A]: calls OBJGMMU+0x200 and returns NV_OK.
            CMD_MC_SET_GMMU_200 => status::OK,
            // 0x2080182c `_nv057466rm` -> `_nv039109rm` [A]: unconditionally returns NOT_SUPPORTED (0x56).
            CMD_BUS_SET_KBIF_PCIE_GEN => status::NOT_SUPPORTED,
            // 0x2080122a `_nv058170rm` [D]: active GPC mask at +0x10.
            CMD_GR_GPC_MASK => match &gpu.gr_fs {
                Some(fs) => {
                    put(params, 0x10, fs.gpc_mask);
                    status::OK
                }
                None => status::NOT_SUPPORTED,
            },
            // 0x20800137 `_nv057803rm` [A]: forwards to 0x2080122a and writes gpcMask at +0x0.
            CMD_GPU_GET_FERMI_GPC_INFO => match &gpu.gr_fs {
                Some(fs) => {
                    put(params, 0, fs.gpc_mask);
                    status::OK
                }
                None => status::NOT_SUPPORTED,
            },
            // 0x20800138 `_nv057805rm` [A]: forwards gpcId (+0x0) to 0x2080122b and writes tpcMask at +0x4.
            CMD_GPU_GET_FERMI_TPC_INFO => match &gpu.gr_fs {
                Some(fs) => {
                    put(params, 4, fs.tpc_mask_of_physical_gpc(get(params, 0)));
                    status::OK
                }
                None => status::NOT_SUPPORTED,
            },
            // 0x20800143 `_nv057903rm` [A]: 1 sets GPU+0x1e38=1, 2 clears it, else INVALID_ARGUMENT.
            CMD_GPU_SET_COMPUTE_PROHIBITED => match get(params, 0) {
                1 => {
                    gpu.props.byte_1e38 = true;
                    status::OK
                }
                2 => {
                    gpu.props.byte_1e38 = false;
                    status::OK
                }
                _ => status::INVALID_ARGUMENT,
            },
            // 0x20800144 `_nv057811rm` [A]: returns 1 if GPU+0x1e38 != 0 else 2.
            CMD_GPU_GET_COMPUTE_PROHIBITED => {
                put(params, 0, if gpu.props.byte_1e38 { 1 } else { 2 });
                status::OK
            }
            // 0x20800130 `_nv057895rm` [A]: sets GPU+0x1e2c compute mode rules (0..4).
            CMD_SET_COMPUTE_MODE_RULES => {
                let rules = get(params, 0);
                if rules < 4 {
                    gpu.props.compute_mode_rules = rules;
                    status::OK
                } else {
                    status::INVALID_ARGUMENT
                }
            }
            // 0x2080013c `_nv057856rm` [A]: returns NV_OK when OBJGCX (GPU+0x22c0) is present.
            CMD_GPU_QUERY_GCX_PRESENT => status::OK,
            // 0x2080014c `_nv057905rm` [A]: marks FB+0x422 if params[0] != 0, returns NV_OK.
            CMD_GPU_SET_FB_422 => status::OK,
            // 0x2080122b `_nv058182rm` [D]: per-GPC TPC mask at +0x14 for gpcId at +0x10.
            // Non-MIG path: `_nv041177rm` reads the table by physical gpcId (0x6cec97) and gives 0
            // for an id at or above the GPC count (0x6cec8d); `_nv057937rm` fills that table by
            // physical index and leaves fused slots at 0 (0x61b7d3..0x61b7f7). Always NV_OK.
            CMD_GR_TPC_MASK => match &gpu.gr_fs {
                Some(fs) => {
                    put(params, 0x14, fs.tpc_mask_of_physical_gpc(get(params, 0x10)));
                    status::OK
                }
                None => status::NOT_SUPPORTED,
            },
            CMD_GRMGR_FS_INFO => match &gpu.gr_fs {
                Some(fs) => grmgr_fs_info(fs, params),
                None => status::NOT_SUPPORTED,
            },
            // The handler clears the block and the GV100 bus object adds nothing.
            CMD_C2C_INFO | CMD_GSP_FEATURES => {
                clear(params);
                status::OK
            }
            CMD_BYTE_TABLE => byte_table(&gpu.props, params),
            CMD_PREDICATE => {
                params[0] = gpu.props.byte_541f;
                status::OK
            }
            // No entries: the flag byte, the entry count and the trailing byte are cleared.
            CMD_BINARY_API_108 => {
                params[0] = 0;
                put(params, 0x84, 0);
                params[0x3d8] = 0;
                status::OK
            }
            CMD_CLASS_LIST => match gpu.class_stage() {
                Some(stage) => class_list_for_arch(gpu.arch(), stage, params),
                // The sweep ran but the display fuse was never read from the GPU.
                None => status::NOT_SUPPORTED,
            },
            0x80_0201 => match gpu.class_stage() {
                Some(stage) => {
                    let arch = gpu.arch();
                    let list_ptr = u64::from(get(params, 8)) | (u64::from(get(params, 12)) << 32);
                    if list_ptr == 0 {
                        let mut count = 0u32;
                        let mut prev = 0u32;
                        for (cls, _) in class_db::records_for_arch(arch, stage) {
                            if cls != prev {
                                count += 1;
                                prev = cls;
                            }
                        }
                        put(params, 0, count);
                        status::OK
                    } else {
                        let cap = get(params, 0);
                        match class_db::class_list_for_arch(arch, stage, cap, self.nested) {
                            Ok(count) => {
                                put(params, 0, count);
                                status::OK
                            }
                            Err(st) => st,
                        }
                    }
                }
                None => status::NOT_SUPPORTED,
            },
            ctrl_ext5::CMD_DEV_GR_CAPS_V2 => {
                if params.len() < 20 {
                    return status::INVALID_PARAM_STRUCT;
                }
                params[0] = 0x61;
                params[1] = 0x32;
                params[6] = 0x2e;
                params[7] = 0x36;
                params[11] = 0x71;
                params[16] = 0x75;
                status::OK
            }
            0x80_1c01 => {
                // `_nv012973rm` (`NV0080_CTRL_CMD_NVDEC_GET_CAPS`, 24 B): requires
                // `capsTblSize == NV0080_CTRL_NVDEC_CAPS_TBL_SIZE (8)` and non-null `capsTbl`,
                // then forwards to `0x80_1c02` (`NV0080_CTRL_CMD_NVDEC_GET_CAPS_V2`).
                if params.len() < 24 || get(params, 0) != 8 || quad(params, 8) == 0 {
                    return status::INVALID_ARGUMENT;
                }
                clear(self.nested);
                if self.nested.len() >= 8 {
                    self.nested[0] = 0x01;
                    self.nested[4] = 0x16;
                }
                status::OK
            }
            0x2080_2002 => {
                // `_nv012984rm` (`NV2080_CTRL_CMD_PERF_GET_LEVEL_INFO`, 24 B): deprecated v1
                // wrapper around `0x2080_200b` (`NV2080_CTRL_CMD_PERF_GET_LEVEL_INFO_V2`).
                // Rejects `perfGetClkInfoListSize > 32` or non-zero size with null pointer,
                // then delegates to `0x2080_200b` (NOT_SUPPORTED on GV100).
                if params.len() < 24 {
                    return status::INVALID_PARAM_STRUCT;
                }
                let list_ptr = quad(params, 8);
                let list_size = get(params, 16);
                if list_size > 32 || (list_size != 0 && list_ptr == 0) {
                    return status::INVALID_ARGUMENT;
                }
                status::NOT_SUPPORTED
            }
            0x80_1c02 => {
                clear(params);
                if params.len() >= 8 {
                    params[0] = 0x01;
                    params[4] = 0x16;
                }
                status::OK
            }
            0x80_1b01 => {
                clear(self.nested);
                status::OK
            }
            0x2080_016c => {
                if params.len() < 8 {
                    return status::INVALID_PARAM_STRUCT;
                }
                let enc_type = get(params, 0);
                if enc_type == 2 {
                    return status::NOT_SUPPORTED;
                }
                if enc_type > 1 {
                    return status::INVALID_ARGUMENT;
                }
                put(params, 4, 100);
                status::OK
            }
            CMD_HOST_CAPS => host_caps(&system, &gpu.props, params),
            CMD_ENGINES => {
                let stage = gpu.engine_stage();
                let arch = gpu.arch();
                // The handler takes the GPU's device lock itself (`_nv054100rm`), which
                // fails for a GPU that gpumgrGetGpu no longer returns.
                if self.gpus.instance_of(entry.gpu_id).is_none() {
                    return status::INVALID_DEVICE;
                }
                match stage {
                    Some(stage) => kernel_ce::engines_for_arch(arch, stage, params),
                    // The copy-engine registers were never read from the GPU.
                    None => status::NOT_SUPPORTED,
                }
            }
            vaspace::CMD_VA_CAPS => self.va_caps(&entry, params),
            vaspace::CMD_P2P_REGISTER_VA_SPACE | vaspace::CMD_P2P_UNREGISTER_VA_SPACE => {
                let exists = self.classes.find(object.client, get(params, 0)).is_some();
                let Some(p2p) = self.classes.p2p_mut(object.client, object.handle) else {
                    return status::INVALID_STATE;
                };
                if method.id == vaspace::CMD_P2P_REGISTER_VA_SPACE {
                    p2p.register(params, exists)
                } else {
                    p2p.unregister(params)
                }
            }
            CMD_PCIE_GPU_ATOMICS => bif::supported_gpu_atomics(&gpu.props.atomics, params),
            // `_nv058615rm` (`NV2080_CTRL_CMD_RC_GET_WATCHDOG_INFO`, 4 bytes):
            // KernelRc +0x148 bit 0 -> out bit 2 (ENABLED), bit 1 -> out bit 0 (DISABLED).
            CMD_RC_GET_WATCHDOG_INFO => {
                let flags = gpu.props.watchdog.flags;
                let mut out = 0u32;
                if (flags & 1) != 0 {
                    out |= 4;
                }
                if (flags & 2) != 0 {
                    out |= 1;
                }
                put(params, 0, out);
                status::OK
            }
            // `_nv057815rm` (`0x20800142`, 4 bytes): returns `*(u32 *)(gpu + 0xca4)` (GPU ID).
            CMD_GPU_GET_ID => {
                if params.len() < 4 {
                    return NvStatus(0x3a);
                }
                put(params, 0, entry.gpu_id);
                status::OK
            }
            // `_nv057841rm` (`0x20800118`, 4 bytes): `1 << (subdevice_instance & 0x1f)`.
            CMD_GPU_GET_SUBDEVICE_MASK => {
                if params.len() < 4 {
                    return NvStatus(0x3a);
                }
                put(params, 0, 1);
                status::OK
            }
            // `_nv057880rm` (`0x20800128`, 4 bytes): `1` when compute-mode refcount < 1, else `2`.
            CMD_GPU_GET_COMPUTE_MODE_RESERVATION_STATE => {
                if params.len() < 4 {
                    return NvStatus(0x3a);
                }
                put(
                    params,
                    0,
                    if gpu.props.compute_reservation == 0 {
                        1
                    } else {
                        2
                    },
                );
                status::OK
            }
            // `_nv058613rm` (`0x20802205`, 4 bytes): returns RC recovery enabled flag (1 on Linux RM).
            CMD_RC_GET_WATCHDOG_TIMEOUT => {
                if params.len() < 4 {
                    return NvStatus(0x3a);
                }
                put(params, 0, 1);
                status::OK
            }
            // `_nv022214rm` (`0x00800287`, 4 bytes): validates 0 (enable) or 1 (disable), else 0x1f.
            CMD_GPU_MODIFY_SW_STATE_PERSISTENCE => {
                if params.len() < 4 {
                    return NvStatus(0x3a);
                }
                match get(params, 0) {
                    0 => {
                        gpu.props.sw_state_persistence = true;
                        status::OK
                    }
                    1 => {
                        gpu.props.sw_state_persistence = false;
                        status::OK
                    }
                    _ => status::INVALID_ARGUMENT,
                }
            }
            // `_nv022215rm` (`0x00800288`, 4 bytes): returns `(gpu+0x91b == 0)` (0=enabled, 1=disabled).
            CMD_GPU_QUERY_SW_STATE_PERSISTENCE => {
                if params.len() < 4 {
                    return NvStatus(0x3a);
                }
                put(params, 0, u32::from(!gpu.props.sw_state_persistence));
                status::OK
            }
            // `_nv057612rm` (`0x20803404`, 2 bytes): clears 2 bytes and returns
            // `[bEccEnabled, bEccScrubbing]` from ECC object (+0x1f81, +0x1f82).
            CMD_ECC_GET_CLIENT_EXPOSED_COUNTERS_INFO => {
                if params.len() < 2 {
                    return NvStatus(0x3a);
                }
                params[0] = 1; // V100 HBM2 ECC enabled
                params[1] = 0; // ECC scrubbing inactive
                status::OK
            }
            // `_nv057812rm` (`0x20800189`, 4 bytes): reads global `_nv029075rm+0x15c` (0 on non-fabric GV100).
            CMD_GPU_GET_FABRIC_STATE => {
                if params.len() < 4 {
                    return NvStatus(0x3a);
                }
                put(params, 0, 0);
                status::OK
            }
            // `_nv057906rm` (`0x20800183`, 4 bytes): GV100 has no MIG (`gpu+0x92d == 0`) -> NOT_SUPPORTED.
            CMD_GPU_SET_MIG_MODE => status::NOT_SUPPORTED,
            // `_nv057853rm` (`0x20800190`, 1 byte): bare-metal GV100 (`_nv060459rm == 0`) -> NOT_SUPPORTED.
            CMD_GPU_SET_VGPU_BAR1_P2P => status::NOT_SUPPORTED,
            // `_nv057852rm` (`0x20800192`, 4 bytes): bare-metal GV100 (`_nv060459rm == 0`) -> INVALID_STATE (0x3b).
            CMD_GPU_SET_VGPU_BAR1_MODE => status::INVALID_STATE,
            // `_nv058506rm` (`0x2080206e`, 12 bytes): domain `0..=4` -> writes `params[4..8] = 0`, else INVALID_ARGUMENT.
            CMD_PERF_GET_PERF_DECREASE_INFO => {
                if params.len() < 12 {
                    return NvStatus(0x3a);
                }
                if get(params, 0) > 4 {
                    return status::INVALID_ARGUMENT;
                }
                put(params, 4, 0);
                status::OK
            }
            // `_nv058404rm` (`0x2080a005`, 8 bytes): `*param = 0`, `param[1] = 2 - (perf+0x881c8 == 0)`.
            CMD_PERF_GET_ACTIVE_CLOCKING => {
                if params.len() < 8 {
                    return NvStatus(0x3a);
                }
                put(params, 0, 0);
                put(
                    params,
                    4,
                    if gpu.props.perf_boost_count == 0 {
                        1
                    } else {
                        2
                    },
                );
                status::OK
            }
            // `_nv058530rm` (`0x2080a006`, 8 bytes) -> `_nv050361rm`: `param[1] == 1` releases, `2` acquires, else 0x1f.
            CMD_PERF_SET_ACTIVE_CLOCKING => {
                if params.len() < 8 {
                    return NvStatus(0x3a);
                }
                match get(params, 4) {
                    1 => {
                        gpu.props.perf_boost_count = gpu.props.perf_boost_count.saturating_sub(1);
                        status::OK
                    }
                    2 => {
                        gpu.props.perf_boost_count = gpu.props.perf_boost_count.saturating_add(1);
                        status::OK
                    }
                    _ => status::INVALID_ARGUMENT,
                }
            }
            // `_nv058553rm` (`0x2080a00e`, 8 bytes) -> `_nv051049rm`: clears byte[4] when `(param[0] & 1) == 0`;
            // GV100 `perf+0x8e5f0 == 0` -> NOT_SUPPORTED.
            CMD_PERF_SET_AUX_POWER_STATE => {
                if params.len() < 8 {
                    return NvStatus(0x3a);
                }
                if (get(params, 0) & 1) == 0 {
                    params[4] = 0;
                }
                status::NOT_SUPPORTED
            }
            // `_nv058552rm` (`0x2080a00f`, 8 bytes): clears `param[0]` and `byte[5]`; GV100 `perf+0x8e5f0 == 0` -> NOT_SUPPORTED.
            CMD_PERF_GET_AUX_POWER_STATE => {
                if params.len() < 8 {
                    return NvStatus(0x3a);
                }
                put(params, 0, 0);
                params[5] = 0;
                status::NOT_SUPPORTED
            }
            // `_nv058174rm` (`0x20801234`, 8 bytes): per-GPC ZCULL mask (`gpc_id < popcount(gpc_mask)` -> `tpc_masks[gpc_id]`).
            CMD_GR_ZCULL_MASK => {
                if params.len() < 8 {
                    return NvStatus(0x3a);
                }
                let fs = gpu.gr_fs.unwrap_or(GrFloorsweeping {
                    gpc_mask: 0x3f,
                    tpc_masks: [0x7f, 0x7f, 0x7f, 0x7f, 0x3f, 0x3f, 0, 0],
                });
                let gpc_id = get(params, 0) as usize;
                if gpc_id >= fs.gpc_mask.count_ones() as usize || gpc_id >= fs.tpc_masks.len() {
                    return status::INVALID_ARGUMENT;
                }
                put(params, 4, fs.tpc_masks[gpc_id]);
                status::OK
            }
            // `_nv058185rm` (`0x20801237`, 8 bytes) & `_nv057807rm` (`0x20800139`, 8 bytes, forwards to `0x20801237`):
            // per-GPC PES/ZCULL info (`gpc_id < popcount(gpc_mask)` -> `0x7` on GV100 3 PES/GPC).
            CMD_GR_PES_MASK | CMD_GPU_GET_FERMI_ZCULL_INFO => {
                if params.len() < 8 {
                    return NvStatus(0x3a);
                }
                let fs = gpu.gr_fs.unwrap_or(GrFloorsweeping {
                    gpc_mask: 0x3f,
                    tpc_masks: [0x7f, 0x7f, 0x7f, 0x7f, 0x3f, 0x3f, 0, 0],
                });
                let gpc_id = get(params, 0) as usize;
                if gpc_id >= fs.gpc_mask.count_ones() as usize {
                    return status::INVALID_ARGUMENT;
                }
                put(params, 4, 0x7);
                status::OK
            }
            // `_nv058344rm` (`0x2080300c`, 8 bytes): validates `link_id = params[0] < 6` on GV100.
            CMD_NVLINK_SET_LINK_POWER => {
                if params.len() < 8 {
                    return NvStatus(0x3a);
                }
                if params[0] >= 6 {
                    return status::INVALID_ARGUMENT;
                }
                status::OK
            }
            // `_nv058284rm` (`0x2080300e`, 8 bytes): validates `link_id = get(0) < 6`, writes 0 (active L0).
            CMD_NVLINK_GET_LINK_POWER => {
                if params.len() < 8 {
                    return NvStatus(0x3a);
                }
                if get(params, 0) >= 6 {
                    return status::INVALID_ARGUMENT;
                }
                put(params, 4, 0);
                status::OK
            }
            // `_nv058342rm` (`0x20803023`, 8 bytes): validates `link_id < 6` (else 0x1f), `params[4] <= 6` (else 0x56).
            CMD_NVLINK_SET_POWER_STATE => {
                if params.len() < 8 {
                    return NvStatus(0x3a);
                }
                if get(params, 0) >= 6 {
                    return status::INVALID_ARGUMENT;
                }
                if params[4] > 6 {
                    return status::NOT_SUPPORTED;
                }
                status::OK
            }
            // `_nv058271rm` (`0x2080303a`, 0 bytes): NVLink link sync/clear.
            CMD_NVLINK_SYNC_LINKS => status::OK,
            // `_nv058629rm` (`0x20802211`, 8 bytes): validates `param[0] < 2 && param[1] < 2`, stores `rc+0x128`/`+0x129`.
            CMD_RC_SET_CLEAN_ERROR_HISTORY => {
                if params.len() < 8 {
                    return NvStatus(0x3a);
                }
                let a = get(params, 0);
                let b = get(params, 4);
                if a >= 2 || b >= 2 {
                    return status::INVALID_ARGUMENT;
                }
                gpu.props.rc_clean_err_hist = [a as u8, b as u8];
                status::OK
            }
            // `_nv057761rm` (`0x20802212`, 8 bytes): reads `rc+0x128` -> `param[0]`, `rc+0x129` -> `param[1]`.
            CMD_RC_GET_CLEAN_ERROR_HISTORY => {
                if params.len() < 8 {
                    return NvStatus(0x3a);
                }
                put(params, 0, u32::from(gpu.props.rc_clean_err_hist[0] != 0));
                put(params, 4, u32::from(gpu.props.rc_clean_err_hist[1] != 0));
                status::OK
            }
            // `_nv057774rm` (`0x20808163`, 4 bytes): resource lock acquire (`0=>8` or unlimited
            // when `unlock_nvenc_sessions` is enabled, `1=>2`, `2=>1`, else 0x69).
            _ => self.subdevice_control_tail(object, &entry, method.id, params),
        }
    }
}

impl<const N: usize, A: RmAlloc> Bound<'_, N, A> {
    #[inline(never)]
    fn subdevice_control_tail(
        &mut self,
        object: &ObjectRef,
        entry: &Entry,
        method_id: u32,
        params: &mut [u8],
    ) -> NvStatus {
        let Some(gpu) = self.gpus.facts_mut(entry.gpu_id) else {
            return super::dispatch_extended(method_id, params).unwrap_or(status::NOT_SUPPORTED);
        };
        match method_id {
            // `_nv058407rm` (`0x2080a034`, 20 bytes): the VBIOS PERF TEST SPEC record.
            ctrl_ext::CMD_PERF_GET_INFO_A034 => {
                ctrl_ext::perf_get_info_a034(params, gpu.perf_test_spec.as_ref())
            }
            // `_nv057886rm` (`0x20808163`, 4 bytes) / `_nv057887rm` (`0x20808164`, 4 bytes):
            // resource lock acquire/release (`kind <= 2`, else 0x1f).
            CMD_GPU_ACQUIRE_RESOURCE_LOCK => resource_lock_control(
                gpu,
                self.classes.find_mut(object.client, object.handle),
                params,
                true,
            ),
            CMD_GPU_RELEASE_RESOURCE_LOCK => resource_lock_control(
                gpu,
                self.classes.find_mut(object.client, object.handle),
                params,
                false,
            ),
            // `_nv057857rm` (`0x20808165`, 1 byte): `params[0] = *(u8*)(gpu + 0x6d65)` (0 on GV100).
            CMD_GPU_GET_BYTE_6D65 => {
                if params.is_empty() {
                    return NvStatus(0x3a);
                }
                params[0] = 0;
                status::OK
            }
            // `_nv058621rm` (`0x208081ea`, 4 bytes): bare-metal GV100 (`gpu+0xe00 == 0`) -> 1, virtual -> 0.
            CMD_GPU_GET_VIRT_BAREMETAL_MODE => {
                if params.len() < 4 {
                    return NvStatus(0x3a);
                }
                put(params, 0, if gpu.props.is_virtual { 0 } else { 1 });
                status::OK
            }
            // `_nv057851rm` (`0x20800167`, 0 bytes): returns OK unconditionally.
            CMD_GPU_NOOP_0167 => status::OK,
            // `_nv057839rm` (`0x208001b2`, 4 bytes): if `gpu+0x915 != 0` (initialized live GPU),
            // calls `_nv030684rm` -> `*params = *(gpu+0x9c8)` (0 = RECOVERY_ACTION_NONE), returns OK;
            // otherwise returns `0xf` (`GPU_IS_LOST`).
            CMD_GPU_QUERY_STATE_01B2 => {
                if !gpu.gpu_initialized {
                    return NvStatus(0xf);
                }
                if params.len() < 4 {
                    return status::INVALID_PARAM_STRUCT;
                }
                put(params, 0, 0);
                status::OK
            }
            // `_nv058703rm` (`0x208001e4`, 1 byte): returns NOT_SUPPORTED unconditionally.
            CMD_GPU_UNSUPPORTED_01E4 => status::NOT_SUPPORTED,
            // `_nv057440rm` (`0x20801817`, 12 bytes): `params[0] = *(bif+0x965)` (0), `params[1] = *(chipset+0x65)` (0).
            CMD_BUS_GET_BIF_CHIPSET_FLAGS => {
                if params.len() < 2 {
                    return NvStatus(0x3a);
                }
                params[0] = 0;
                params[1] = 0;
                status::OK
            }
            // `_nv058340rm` (`0x20803086`, 1 byte): non-MIG GV100 (`_nv041840rm == 0`) -> NOT_SUPPORTED.
            CMD_NVLINK_SET_MIG_FABRIC => status::NOT_SUPPORTED,
            // `_nv058273rm` (`0x20803087`, 1 byte): `params[0] = *(nvlink+0x1660)` (0 on GV100).
            CMD_NVLINK_GET_BYTE_1660 => {
                if params.is_empty() {
                    return NvStatus(0x3a);
                }
                params[0] = 0;
                status::OK
            }
            // `_nv058372rm` (`0x2080a02a`, 1 byte): `params[0] = *(perf+0x88221)` (0 on GV100).
            CMD_PERF_GET_BYTE_88221 => {
                if params.is_empty() {
                    return NvStatus(0x3a);
                }
                params[0] = 0;
                status::OK
            }
            // `_nv058373rm` (`0x2080a02b`, 1 byte): `params[0] = *(perf+0x88222)` (0 on GV100).
            CMD_PERF_GET_BYTE_88222 => {
                if params.is_empty() {
                    return NvStatus(0x3a);
                }
                params[0] = 0;
                status::OK
            }
            // `_nv058539rm` (`0x2080a02f`, 1 byte): `params[0] = *(perf+0x353)`
            // (`SLI_GPU_BOOST_SYNC`, set to 1 by `_nv005850rm` on discrete Maxwell/Pascal/GV100).
            CMD_PERF_GET_BYTE_353 => {
                if params.is_empty() {
                    return NvStatus(0x3a);
                }
                let [architecture, implementation, _] = gpu.arch();
                params[0] = ctrl_ext::perf_sli_gpu_boost_sync_default(architecture, implementation);
                status::OK
            }
            // `_nv058385rm` (`0x2080a030`, 4 bytes): `param[0] = (*(perf+0x337) != 0)`.
            CMD_PERF_GET_FLAG_337 => {
                if params.len() < 4 {
                    return NvStatus(0x3a);
                }
                put(params, 0, u32::from(gpu.props.perf_flag_337));
                status::OK
            }
            // `_nv058522rm` (`0x2080a031`, 8 bytes): validates `param[1] <= 1`, returns previous
            // `perf+0x337` in bit 0 of `param[0]` (preserving bits 31:1), stores `param[1] != 0`.
            CMD_PERF_SET_FLAG_337 => {
                if params.len() < 8 {
                    return NvStatus(0x3a);
                }
                let next = get(params, 4);
                if (next & !1u32) != 0 {
                    return status::INVALID_ARGUMENT;
                }
                let prev = get(params, 0);
                let out0 = if gpu.props.perf_flag_337 {
                    prev | 1
                } else {
                    prev & !1
                };
                put(params, 0, out0);
                gpu.props.perf_flag_337 = next != 0;
                status::OK
            }
            // `_nv058292rm` (`0x20803041`, 8 bytes): GV100 `knvlink+0x815 == 0` -> NOT_SUPPORTED.
            CMD_NVLINK_GET_BYTE_30540 => status::NOT_SUPPORTED,
            // `_nv058525rm` (`0x2080a08d`, 8 B) & `_nv058391rm` (`0x2080a08e`, 1 B): GV100 `perf+0x357 == 0` -> NOT_SUPPORTED.
            CMD_PERF_SET_357 | CMD_PERF_GET_357_BYTE => status::NOT_SUPPORTED,
            // `_nv058543rm` (`0x2080a0a0`, 8 bytes): `param[0] = *(perf+0x1b98)`, `param[1] = *(perf+0x1b9c)` (0, 0).
            CMD_PERF_GET_WORDS_1B98 => {
                if params.len() < 8 {
                    return NvStatus(0x3a);
                }
                put(params, 0, 0);
                put(params, 4, 0);
                status::OK
            }
            // `_nv058378rm` (`0x2080a0ba`, 1 byte): returns OK unconditionally.
            CMD_PERF_NOOP_A0BA => status::OK,
            // `_nv058376rm` (`0x2080a0bb`, 1 byte): `params[0] = *(*(clk+0x14b8)+0x179)` (0 on GV100).
            CMD_PERF_GET_CLK_BYTE_179 => {
                if params.is_empty() {
                    return NvStatus(0x3a);
                }
                params[0] = 0;
                status::OK
            }
            // `_nv058500rm` (`0x2080a0f4`, 6 bytes): GV100 `perf+0x88226 == 0` -> sets `params[0]=0`,
            // `params[2..6] = [0xff, 0, 0xff, 0]` and returns NOT_SUPPORTED.
            CMD_PERF_GET_BYTE_88226 => {
                if params.len() < 6 {
                    return NvStatus(0x3a);
                }
                params[0] = 0;
                params[2] = 0xff;
                params[3] = 0;
                params[4] = 0xff;
                params[5] = 0;
                status::NOT_SUPPORTED
            }
            // `_nv058680rm` (`0x20804002`, 4 B) & `_nv058667rm` (`0x20804008`, 4 B): unconditional NOT_SUPPORTED.
            CMD_VGPU_UNSUPPORTED_4002 | CMD_VGPU_UNSUPPORTED_4008 => status::NOT_SUPPORTED,
            // `_nv058374rm` (`0x2080a03a`, 1 byte): GV100 `perf+0x88223 == 0` -> NOT_SUPPORTED.
            CMD_PERF_SET_BYTE_88223 => status::NOT_SUPPORTED,
            // `_nv058507rm` (`0x2080a06c`, 1 byte): `params[0] = *(perf+0x8da2c)` (0 on GV100).
            CMD_PERF_GET_BYTE_8DA2C => {
                if params.is_empty() {
                    return NvStatus(0x3a);
                }
                params[0] = 0;
                status::OK
            }
            // `_nv057533rm` (`0x20809065`, 4 bytes): validates `param[0] != 0`, else 0x1f.
            CMD_CLK_SET_PUBLIC_DOMAIN_65 => {
                if params.len() < 4 {
                    return NvStatus(0x3a);
                }
                if get(params, 0) == 0 {
                    return status::INVALID_ARGUMENT;
                }
                status::OK
            }
            // `_nv058343rm` (`0x20803092`, 1 byte): stores `params[0]` into `knvlink+0x30678`, returns OK.
            CMD_NVLINK_SET_BYTE_30678 => {
                if params.is_empty() {
                    return NvStatus(0x3a);
                }
                status::OK
            }
            // `_nv057551rm` (`0x20809038`, 4 B) & `_nv057575rm` (`0x20809039`, 4 B): GV100 `clk+0x7f6 == 0` -> NOT_SUPPORTED.
            CMD_CLK_GET_FLAG_7F6 | CMD_CLK_SET_FLAG_7F6 => status::NOT_SUPPORTED,
            // `_nv058516rm` (`0x2080a053`, 8 B), `_nv058439rm` (`0x2080a06f`, 4 B),
            // `_nv058380rm` (`0x2080a074`, 1 B), `_nv058529rm` (`0x2080a085`, 1 B),
            // `_nv058361rm` (`0x2080a08c`, 4 B): feature-gated on GV100 -> NOT_SUPPORTED.
            CMD_PERF_SET_FLAG_340
            | CMD_PERF_GET_FLAG_378
            | CMD_PERF_SET_FLAG_881F0
            | CMD_PERF_SET_BYTE_8F208
            | CMD_PERF_QUERY_357 => status::NOT_SUPPORTED,
            // `_nv058382rm` (`0x2080a054`, 8 bytes): GV100 `perf+0x33b == 0` -> `param[1] = 1`, OK.
            CMD_PERF_GET_FLAG_33B => {
                if params.len() < 8 {
                    return NvStatus(0x3a);
                }
                put(params, 4, 1);
                status::OK
            }
            // `_nv058551rm` (`0x2080a05e`, 8 bytes): `param[0] = *(perf+0x88210)`, `param[1] = sum` (0, 0).
            // `_nv058423rm` (`0x2080a063`, 8 bytes): `param[0] = 0`, `param[1] = *(perf+0x1b70)` (0).
            CMD_PERF_GET_COUNTERS_88210 | CMD_PERF_GET_WORD_1B70 => {
                if params.len() < 8 {
                    return NvStatus(0x3a);
                }
                put(params, 0, 0);
                put(params, 4, 0);
                status::OK
            }
            // `_nv058440rm` (`0x2080a06e`, 1 byte): `params[0] = *(perf+0x378)` (0 on GV100).
            CMD_PERF_GET_BYTE_378 => {
                if params.is_empty() {
                    return NvStatus(0x3a);
                }
                params[0] = 0;
                status::OK
            }
            // `_nv022211rm` (`0x0080028e`, 1 byte): `params[0] = *(u8*)(gpu + 0x541d)` (0 on GV100).
            CMD_GPU_GET_BYTE_541D => {
                if params.is_empty() {
                    return NvStatus(0x3a);
                }
                params[0] = 0;
                status::OK
            }
            // `_nv022208rm` -> `_nv030737rm` (`0x0080028c`, 12 bytes):
            // `NV0080_CTRL_CMD_GPU_GET_SPARSE_TEXTURE_COMPUTE_MODE`.
            ctrl_ext::CMD_DEV_GPU_GET_VIRTUALIZATION_SWITCH => {
                let [architecture, implementation, _] = gpu.arch();
                ctrl_ext::dev_gpu_get_sparse_texture_compute_mode(
                    params,
                    architecture,
                    implementation,
                    gpu.vram_total_bytes,
                )
            }
            // `_nv022162rm` (`0x0080180d`, 12 bytes): the OBJDMA flags `_nv005860rm` sets for
            // the chip index.
            ctrl_ext::CMD_DEV_DMA_GET_CAPS => ctrl_ext::dev_dma_get_caps(
                params,
                ctrl_ext::dma_caps(
                    gpu.maxwell_pascal_chip_index()
                        .unwrap_or(ctrl_ext::DMA_CAPS_DEFAULT_CHIP_INDEX),
                ),
            ),
            // `_nv022221rm` (`0x00800290`, 0 bytes): no display engine on headless GV100 -> OK.
            CMD_GPU_SYNC_DISPLAY_OWNER => status::OK,
            // `_nv022210rm` (`0x00800298`, 8 bytes): non-MIG GV100 writes `params[0] = *(u8*)(gpu+0x96a)` (0).
            CMD_GPU_GET_BYTE_96A => {
                if params.is_empty() {
                    return NvStatus(0x3a);
                }
                params[0] = 0;
                status::OK
            }
            // `_nv058618rm` (`0x20802207`, 0 bytes): resets RC recovery counter and returns OK.
            CMD_RC_RESET_COUNTER => status::OK,
            CMD_RC_ENABLE_WATCHDOG
            | CMD_RC_DISABLE_WATCHDOG
            | CMD_RC_RELEASE_WATCHDOG_REQUESTS
            | CMD_RC_SOFT_DISABLE_WATCHDOG => {
                let operation = match method_id {
                    CMD_RC_ENABLE_WATCHDOG => kernel_rc::OP_ENABLE,
                    CMD_RC_DISABLE_WATCHDOG => kernel_rc::OP_DISABLE,
                    CMD_RC_SOFT_DISABLE_WATCHDOG => kernel_rc::OP_SOFT_DISABLE,
                    _ => kernel_rc::OP_RELEASE,
                };
                let mut requests = entry.watchdog;
                let result =
                    kernel_rc::change_state(&mut gpu.props.watchdog, &mut requests, operation);
                if let Some(holder) = self.classes.find_mut(object.client, object.handle) {
                    holder.watchdog = requests;
                }
                result
            }
            // `NV2080_CTRL_CMD_FB_GET_SEMAPHORE_SURFACE_LAYOUT` (`0x2080_1352`, 32 B,
            // `subdeviceCtrlCmdGbGetSemaphoreSurfaceLayout_IMPL` `0x257160`):
            // +0x00 maxSubmittedOffset = 0x18, +0x08 monitoredFenceThresholdOffset = 0x10,
            // +0x10 size (stride) = 0x20, +0x18 caps (0 on Volta/Turing, 3 on Ampere+).
            ctrl_ext::CMD_FB_GET_COMPRESSION_CAPS_1352 => {
                if params.len() < 32 {
                    return status::INVALID_PARAM_STRUCT;
                }
                put(params, 0, SEMSURF_MAX_SUBMITTED_OFF as u32);
                put(params, 4, (SEMSURF_MAX_SUBMITTED_OFF >> 32) as u32);
                put(params, 8, SEMSURF_MONITORED_FENCE_OFF as u32);
                put(params, 12, (SEMSURF_MONITORED_FENCE_OFF >> 32) as u32);
                put(params, 16, SEMSURF_STRIDE as u32);
                put(params, 20, (SEMSURF_STRIDE >> 32) as u32);
                put(params, 24, gpu.semsurf_caps());
                status::OK
            }
            // Host-side `NV_SEMAPHORE_SURFACE` (`0x00da`, `semsurfCtrlCmd*` in 580.178.04 open-RM):
            // `0x00da_0001` (`REF_MEMORY`), `0x00da_0003` (`REGISTER_WAITER`), `0x00da_0004`
            // (`SET_VALUE`), and `0x00da_0005` (`UNREGISTER_WAITER`) are handled in `Node::control()`.
            0x00da_0001 if object.class == CLASS_SEMAPHORE_SURFACE => status::OK,
            // NV_SEMAPHORE_SURFACE_CTRL_CMD_BIND_CHANNEL (`0x00da_0002`, 40 bytes) &
            // NV_SEMAPHORE_SURFACE_CTRL_CMD_UNBIND_CHANNEL (`0x00da_0006`, 40 bytes):
            // validate `hChannel` belongs to this client and `numNotifyIndices <= 8`.
            0x00da_0002 | 0x00da_0006 if object.class == CLASS_SEMAPHORE_SURFACE => {
                if params.len() < 40 {
                    return status::INVALID_PARAM_STRUCT;
                }
                let h_channel = get(params, 0);
                let num_indices = get(params, 4);
                if !self.classes.is_channel(object.client, h_channel) {
                    return status::INVALID_OBJECT_HANDLE;
                }
                if num_indices > 8 {
                    return status::INVALID_PARAMETER;
                }
                status::OK
            }
            // `_nv058100rm` (`0x20800a80`, 16 bytes): `perf+0x8f1f0`, `perf+0x355`, `perf+0x353`.
            ctrl_ext::CMD_INTERNAL_PERF_GET_8F1F0 => {
                let [architecture, implementation, _] = gpu.arch();
                ctrl_ext::internal_perf_get_8f1f0(
                    params,
                    ctrl_ext::perf_sli_gpu_boost_sync_default(architecture, implementation),
                )
            }
            // `_nv058610rm` (`0x2080a709`, 8 bytes): GPU+0x6b40 as the HAL sets it at PreInit.
            ctrl_ext::CMD_LPWR_GET_FEATURE_A709 => {
                let [architecture, implementation, _] = gpu.arch();
                ctrl_ext::lpwr_get_feature_a709(
                    params,
                    ctrl_ext::lpwr_a709_value(architecture, implementation),
                )
            }
            _ => super::dispatch_extended(method_id, params).unwrap_or(status::NOT_SUPPORTED),
        }
    }
}

#[inline(never)]
fn perf_get_current_pstate(gpu: &GpuFacts, params: &mut [u8]) -> NvStatus {
    if params.len() < 4 {
        return NvStatus(0x3a);
    }
    // NV2080_CTRL_PERF_PSTATES_P0 = 0x1, NV2080_CTRL_PERF_PSTATES_P8 = 0x100.
    let pstate = 1u32 << gpu.current_pstate_index();
    put(params, 0, pstate);
    status::OK
}

#[inline(never)]
fn resource_lock_control(
    gpu: &mut GpuFacts,
    holder: Option<&mut Entry>,
    params: &mut [u8],
    acquire: bool,
) -> NvStatus {
    if params.len() < 4 {
        return NvStatus(0x3a);
    }
    let kind = get(params, 0) as usize;
    if kind > 2 {
        return status::INVALID_ARGUMENT;
    }
    if acquire {
        let limit = match kind {
            0 if gpu.props.unlock_nvenc_sessions => u32::MAX,
            0 => 8,
            1 => 2,
            _ => 1,
        };
        if gpu.props.resource_locks[kind] >= limit {
            return NvStatus(0x69);
        }
        gpu.props.resource_locks[kind] = gpu.props.resource_locks[kind].saturating_add(1);
        if let Some(holder) = holder {
            holder.resource_locks[kind] = holder.resource_locks[kind].saturating_add(1);
        }
    } else if let Some(holder) = holder {
        if holder.resource_locks[kind] > 0 {
            holder.resource_locks[kind] -= 1;
            gpu.props.resource_locks[kind] = gpu.props.resource_locks[kind].saturating_sub(1);
        }
    }
    status::OK
}

#[cfg(test)]
mod waiter_tests {
    use super::*;

    #[test]
    fn unregistering_removes_the_waiter_registered_first() {
        let waiter = |wait_val, new_val| SemSurfWaiter {
            semsurf_id: 1,
            gpu: 5,
            client: 2,
            handle: 3,
            index: 0,
            wait_val,
            new_val,
            notify_handle: 0,
            callback_fn: 0,
            callback_arg: 0,
            os_record: 0,
            order: 0,
            threshold_pending: false,
        };
        let mut classes: GpuClasses<0> = GpuClasses::new();
        assert!(classes.add_semsurf_waiter(waiter(7, 8)).is_some());
        assert!(classes.add_semsurf_waiter(waiter(10, 11)).is_some());
        assert!(classes.remove_semsurf_waiter(2, 1, 0, 7, 0));
        assert!(classes.add_semsurf_waiter(waiter(20, 21)).is_some());
        // Takes the slot before the other one with the same key.
        assert!(classes.add_semsurf_waiter(waiter(10, 12)).is_some());
        assert_eq!(classes.semsurf_waiters[0].map(|w| w.new_val), Some(12));

        assert!(classes.remove_semsurf_waiter(2, 1, 0, 10, 0));
        let left: std::vec::Vec<u64> = classes
            .semsurf_waiters
            .iter()
            .flatten()
            .map(|w| w.new_val)
            .collect();
        assert_eq!(left, [12, 21]);
    }

    #[test]
    fn p0_2_indexed_va_space_isolation_late_pdb_bind_shared_space_dma_and_sparse_ref() {
        let mut classes: GpuClasses<0> = GpuClasses::new();
        let gpu_id = 0x100u32;
        let mk_device = |client: u32, handle: u32, sid: u64, pdb: Option<PageDir>| Entry {
            client,
            handle,
            parent: client,
            kind: Kind::Device,
            gpu_id,
            instance: 0,
            cache_instance: Some(0),
            watchdog: Requests::default(),
            resource_locks: [0; 3],
            va_mode: 0,
            va_plain: true,
            default_va_geometry: true,
            dma_offset: 0,
            dma_limit: 0,
            default_pdb: pdb,
            default_space_id: sid,
            ctxdma_flags: 0,
            ctxdma_offset: 0,
            ctxdma_limit: 0,
            is_notifier: false,
        };
        let mk_child = |client: u32, handle: u32, parent: u32, kind: Kind| Entry {
            client,
            handle,
            parent,
            kind,
            gpu_id,
            instance: 0,
            cache_instance: Some(0),
            watchdog: Requests::default(),
            resource_locks: [0; 3],
            va_mode: 0,
            va_plain: false,
            default_va_geometry: false,
            dma_offset: 0,
            dma_limit: 0,
            default_pdb: None,
            default_space_id: 0,
            ctxdma_flags: 0,
            ctxdma_offset: 0,
            ctxdma_limit: 0,
            is_notifier: false,
        };

        // 1. Multi-client devices: Client 1 (sid=1) and Client 2 (sid=2) start unbound (pdb=0),
        //    plus Client 3 shares Client 1's default_space_id (sid=1).
        let sid1 = classes.alloc_space_id();
        let sid2 = classes.alloc_space_id();
        let pdb1 = PageDir {
            address: 0x4_0000_0000,
            entries: 16,
            sysmem: false,
        };
        let pdb2 = PageDir {
            address: 0x5_0000_0000,
            entries: 16,
            sysmem: false,
        };
        classes
            .insert_entry(mk_device(1, 0x80, sid1, None))
            .unwrap();
        classes
            .insert_entry(mk_device(2, 0x80, sid2, None))
            .unwrap();
        classes
            .insert_entry(mk_device(3, 0x80, sid1, None))
            .unwrap();
        // Insert an unstamped virtual allocation for Client 1 (simulating direct insert / dup).
        classes
            .insert_entry(mk_child(1, 0x100, 0x80, Kind::Memory))
            .unwrap();
        let ext_a = memory::Extent {
            base: 0x1_2000_0000,
            last: 0x1_201f_ffff,
        };
        classes
            .memory
            .insert(memory::Object {
                client: 1,
                handle: 0x100,
                gpu: gpu_id,
                size: 0x20_0000,
                backing: Backing::Virtual {
                    space: 0,
                    range: Some(ext_a),
                    pte_kind: 0,
                    page_size: memory::PAGE_64K,
                    sparse: true,
                },
                p2p: 0,
                device_read_only: false,
                duped: false,
            })
            .unwrap();

        // Before PDB late-bind, Client 1 and Client 2 both sit on default pdb=0 -> alloc_dma_va
        // for Client 2 avoids ext_a (GV100 shared native default root semantics).
        classes
            .insert_entry(mk_child(2, 0x70, 0x80, Kind::Memory))
            .unwrap();
        let (va_shared, slot_shared) = classes
            .alloc_dma_va(
                2, 0, 0x70, 0x90, gpu_id, 0, sid2, 0x20_0000, 0x20_0000, None,
            )
            .expect("va while both pdb=0");
        assert!(va_shared > ext_a.last);
        classes.memory.rollback_dma_va(slot_shared, None);

        // 2. Late-bind distinct PDBs to Client 1 (propagates to Client 3) and Client 2.
        assert_eq!(
            classes.set_device_default_directory(1, 0x80, Some(pdb1)),
            status::OK
        );
        assert_eq!(
            classes.set_device_default_directory(2, 0x80, Some(pdb2)),
            status::OK
        );
        // After PDB late-bind, Client 1's virtual object stamp moved from pdb=0 -> pdb1!
        // Client 2 (pdb2, sid2) is now completely isolated and gets ext_a.base directly!
        let (va_iso, _slot_iso) = classes
            .alloc_dma_va(
                2,
                0,
                0x70,
                0x91,
                gpu_id,
                pdb2.address,
                sid2,
                0x20_0000,
                0x20_0000,
                None,
            )
            .expect("isolated va after late PDB bind");
        assert_eq!(va_iso, ext_a.base);

        // 3. Shared VA space: Client 3 shares sid1 + pdb1 with Client 1, so alloc_dma_va avoids ext_a!
        classes
            .insert_entry(mk_child(3, 0x70, 0x80, Kind::Memory))
            .unwrap();
        let (va_c3, _) = classes
            .alloc_dma_va(
                3,
                0,
                0x70,
                0x92,
                gpu_id,
                pdb1.address,
                sid1,
                0x20_0000,
                0x20_0000,
                None,
            )
            .expect("shared va for client 3");
        assert!(va_c3 > ext_a.last);

        // 4. Explicit SplitVAS + late `set_split_vas_directory` + `dup_space` + `has_other_sparse_virtual_ref`.
        let split_sid = classes.alloc_space_id();
        let split_pdb = PageDir {
            address: 0x6_0000_0000,
            entries: 16,
            sysmem: false,
        };
        classes
            .insert_entry(mk_child(1, 0x90f1, 0x80, Kind::VaSpace))
            .unwrap();
        classes
            .insert_space_entry(SpaceEntry {
                client: 1,
                handle: 0x90f1,
                space_id: split_sid,
                space: Constructed::New(VaSpace::DEVICE_DEFAULT),
                directory: None,
            })
            .unwrap();
        classes
            .insert_entry(mk_child(2, 0x90f2, 0x80, Kind::VaSpace))
            .unwrap();
        assert_eq!(classes.dup_space(1, 0x90f1, 2, 0x90f2), status::OK);

        // Insert sparse virtual objects in Client 1's explicit SplitVAS and Client 2's duped SplitVAS.
        classes
            .insert_entry(mk_child(1, 0x500, 0x80, Kind::Memory))
            .unwrap();
        classes
            .insert_entry(mk_child(2, 0x501, 0x80, Kind::Memory))
            .unwrap();
        classes
            .memory
            .insert_stamped(
                memory::Object {
                    client: 1,
                    handle: 0x500,
                    gpu: gpu_id,
                    size: 0x20_0000,
                    backing: Backing::Virtual {
                        space: 0x90f1,
                        range: Some(ext_a),
                        pte_kind: 0,
                        page_size: memory::PAGE_64K,
                        sparse: true,
                    },
                    p2p: 0,
                    device_read_only: false,
                    duped: false,
                },
                memory::VirtRootStamp::resolved(gpu_id, true, 0, split_sid),
            )
            .unwrap();
        classes
            .memory
            .insert_stamped(
                memory::Object {
                    client: 2,
                    handle: 0x501,
                    gpu: gpu_id,
                    size: 0x20_0000,
                    backing: Backing::Virtual {
                        space: 0x90f2,
                        range: Some(ext_a),
                        pte_kind: 0,
                        page_size: memory::PAGE_64K,
                        sparse: true,
                    },
                    p2p: 0,
                    device_read_only: false,
                    duped: true,
                },
                memory::VirtRootStamp::resolved(gpu_id, true, 0, split_sid),
            )
            .unwrap();

        // Bind split_pdb late and verify both handles still match each other via `has_other_sparse_virtual_ref`
        // while NOT falsely matching Client 1's default-space handle 0x100 (at the exact same ext_a!).
        assert_eq!(
            classes.set_split_vas_directory(1, 0x90f1, Some(split_pdb)),
            status::OK
        );
        assert_eq!(
            classes.has_other_sparse_virtual_ref(
                1,
                0x500,
                gpu_id,
                0x90f1,
                split_pdb.address,
                split_sid,
                ext_a,
                false,
            ),
            Some((2, 0x501))
        );
        assert_eq!(
            classes.has_other_sparse_virtual_ref(
                1,
                0x100,
                gpu_id,
                0,
                pdb1.address,
                sid1,
                ext_a,
                false,
            ),
            None
        );

        // 5. `dma_maps` record in split_sid blocks `alloc_dma_va` in the same split_sid via indexed lookup,
        //    but does NOT block unrelated Client 2 default space.
        let rec = DmaMapRecord {
            client: 1,
            dma: 0x500,
            memory: 0x999,
            resolved_mem: 0x999,
            gpu: gpu_id,
            space_pdb: split_pdb.address,
            space_id: split_sid,
            va: 0x1_2020_0000,
            size: 0x20_0000,
            phys_gpu: gpu_id,
            phys_size: 0x20_0000,
            phys_backing: None,
            pending_cleanup: false,
            hw_mapped: true,
            mem_mapper_cleanup: false,
            dma_sparse: false,
        };
        assert!(classes.dma_map_push(rec).is_some());
        let (va_split, _) = classes
            .alloc_dma_va(
                1,
                0x90f1,
                0x500,
                0x99a,
                gpu_id,
                split_pdb.address,
                split_sid,
                0x20_0000,
                0x20_0000,
                None,
            )
            .expect("split_vas dma va");
        assert!(
            va_split >= 0x1_2040_0000,
            "must avoid both ext_a and dma_maps record at 0x1_2020_0000 (got {va_split:#x})"
        );
    }

    #[test]
    fn p0_2_device_remove_refreshes_orphan_virtual_root_stamps() {
        let mut classes: GpuClasses<64> = GpuClasses::new();
        let gpu_id = 0x100u32;
        let mk_device = |client: u32, handle: u32, sid: u64, pdb: Option<PageDir>| Entry {
            client,
            handle,
            parent: client,
            kind: Kind::Device,
            gpu_id,
            instance: 0,
            cache_instance: Some(0),
            watchdog: Requests::default(),
            resource_locks: [0; 3],
            va_mode: 0,
            va_plain: true,
            default_va_geometry: true,
            dma_offset: 0,
            dma_limit: 0,
            default_pdb: pdb,
            default_space_id: sid,
            ctxdma_flags: 0,
            ctxdma_offset: 0,
            ctxdma_limit: 0,
            is_notifier: false,
        };
        let sid1 = classes.alloc_space_id();
        let sid_alt = classes.alloc_space_id();
        let pdb1 = PageDir {
            address: 0x7_0000_0000,
            entries: 16,
            sysmem: false,
        };
        let pdb_alt = PageDir {
            address: 0x8_0000_0000,
            entries: 16,
            sysmem: false,
        };
        classes
            .insert_entry(mk_device(1, 0x80, sid1, Some(pdb1)))
            .unwrap();
        let ext_orphan = memory::Extent {
            base: 0x1_2000_0000,
            last: 0x1_201f_ffff,
        };
        // Orphan `handle == 0, space == 0` virtual (as recorded on `reserve_page_tables` failure).
        classes
            .memory
            .insert_stamped(
                memory::Object {
                    client: 1,
                    handle: 0,
                    gpu: gpu_id,
                    size: 0x20_0000,
                    backing: Backing::Virtual {
                        space: 0,
                        range: Some(ext_orphan),
                        pte_kind: 0,
                        page_size: memory::PAGE_64K,
                        sparse: false,
                    },
                    p2p: 0,
                    device_read_only: false,
                    duped: false,
                },
                memory::VirtRootStamp::resolved(gpu_id, false, pdb1.address, sid1),
            )
            .unwrap();
        assert_eq!(
            classes.memory.virt_object_stamp(0),
            memory::VirtRootStamp::resolved(gpu_id, false, pdb1.address, sid1)
        );

        // Removing the only `Kind::Device` with `default_space_id = sid1` refreshes the orphan
        // stamp to match unindexed `resolve_hw_root_in` (`(gpu_id, false, 0, 0)`).
        assert!(classes.remove(1, 0x80).is_some());
        let expected_after_remove = resolve_hw_root_in(
            &classes.spaces,
            &classes.space_index,
            classes.spaces_live,
            &classes.entries,
            &classes.entry_index,
            &classes.device_by_client_index,
            classes.devices_live,
            1,
            0,
            gpu_id,
            0,
            None,
        )
        .expect("orphan still resolves to native default root");
        assert_eq!(expected_after_remove, (gpu_id, false, 0, 0));
        assert_eq!(
            classes.memory.virt_object_stamp(0),
            memory::VirtRootStamp::resolved(gpu_id, false, 0, 0)
        );

        // Re-adding two devices for client 1 re-stamps the zero-sid orphan to the first device,
        // and removing that first device refreshes the orphan to the remaining device's space.
        classes
            .insert_entry(mk_device(1, 0x80, sid1, Some(pdb1)))
            .unwrap();
        assert_eq!(
            classes.memory.virt_object_stamp(0),
            memory::VirtRootStamp::resolved(gpu_id, false, pdb1.address, sid1)
        );
        classes
            .insert_entry(mk_device(1, 0x81, sid_alt, Some(pdb_alt)))
            .unwrap();
        assert!(classes.remove(1, 0x80).is_some());
        let expected_fallback = resolve_hw_root_in(
            &classes.spaces,
            &classes.space_index,
            classes.spaces_live,
            &classes.entries,
            &classes.entry_index,
            &classes.device_by_client_index,
            classes.devices_live,
            1,
            0,
            gpu_id,
            0,
            None,
        )
        .expect("orphan falls back to remaining device");
        assert_eq!(expected_fallback, (gpu_id, false, pdb_alt.address, sid_alt));
        assert_eq!(
            classes.memory.virt_object_stamp(0),
            memory::VirtRootStamp::resolved(gpu_id, false, pdb_alt.address, sid_alt)
        );

        // Removing a `default_space_id == 0` device while `has_zero_sid_virtuals()` is true
        // also refreshes any child virtual stamped against that device.
        assert!(classes.remove(1, 0x81).is_some());
        assert_eq!(
            classes.memory.virt_object_stamp(0),
            memory::VirtRootStamp::resolved(gpu_id, false, 0, 0)
        );
        classes
            .insert_entry(mk_device(1, 0x82, 0, Some(pdb1)))
            .unwrap();
        let mut child_entry = mk_device(1, 0x101, 0, None);
        child_entry.parent = 0x82;
        child_entry.kind = Kind::Memory;
        classes.insert_entry(child_entry).unwrap();
        let ext_child = memory::Extent {
            base: 0x1_2020_0000,
            last: 0x1_203f_ffff,
        };
        classes
            .memory
            .insert_stamped(
                memory::Object {
                    client: 1,
                    handle: 0x101,
                    gpu: gpu_id,
                    size: 0x20_0000,
                    backing: Backing::Virtual {
                        space: 0,
                        range: Some(ext_child),
                        pte_kind: 0,
                        page_size: memory::PAGE_64K,
                        sparse: false,
                    },
                    p2p: 0,
                    device_read_only: false,
                    duped: false,
                },
                memory::VirtRootStamp::resolved(gpu_id, false, pdb1.address, 0),
            )
            .unwrap();
        assert_eq!(
            classes.memory.virt_object_stamp(1),
            memory::VirtRootStamp::resolved(gpu_id, false, pdb1.address, 0)
        );
        assert!(classes.remove(1, 0x82).is_some());
        let expected_after_zero_sid_remove = resolve_hw_root_in(
            &classes.spaces,
            &classes.space_index,
            classes.spaces_live,
            &classes.entries,
            &classes.entry_index,
            &classes.device_by_client_index,
            classes.devices_live,
            1,
            0x101,
            gpu_id,
            0,
            None,
        )
        .expect("child virtual resolves to native default after device removal");
        assert_eq!(expected_after_zero_sid_remove, (gpu_id, false, 0, 0));
        assert_eq!(
            classes.memory.virt_object_stamp(1),
            memory::VirtRootStamp::resolved(gpu_id, false, 0, 0)
        );
    }
}

#[cfg(test)]
mod lowest_indexed_slot_tests {
    use super::*;

    #[test]
    fn a_duplicate_key_resolves_to_the_lowest_slot() {
        let first = Entry {
            client: 0xc1d0_0001,
            handle: 0x1001,
            parent: 0xc1d0_0001,
            kind: Kind::Device,
            gpu_id: 1,
            instance: 0,
            cache_instance: None,
            watchdog: crate::rmapi::providers::kernel_rc::Requests::default(),
            resource_locks: [0; 3],
            va_mode: 0,
            va_plain: false,
            default_va_geometry: false,
            dma_offset: 0,
            dma_limit: 0,
            default_pdb: None,
            default_space_id: 0,
            ctxdma_flags: 0,
            ctxdma_offset: 0,
            ctxdma_limit: 0,
            is_notifier: false,
        };
        let mut entries: Slab<Entry> = Slab::new();
        let mut index: HandleIndex = HandleIndex::new();
        for e in [first, Entry { gpu_id: 2, ..first }] {
            index.insert(e.client, e.handle, entries.insert(e).unwrap());
        }
        assert!(index.is_active());
        // The chain yields the newer slot first.
        assert_eq!(index.find(first.client, first.handle, |_| true), Some(1));
        assert_eq!(
            lowest_indexed_slot(&entries, &index, first.client, first.handle),
            Some(0)
        );
        assert_eq!(
            lowest_indexed_slot(&entries, &index, first.client, 0x1002),
            None
        );
    }

    #[test]
    fn dma_maps_and_live_counters_preserve_exact_semantics() {
        let mut classes: GpuClasses<0> = GpuClasses::new();
        assert_eq!(classes.dma_maps_live, 0);
        assert_eq!(classes.dma_maps_pending, 0);
        assert!(!classes.dma_maps_active_may_ref(1, 0x10));

        // 1) Reserve + cancel keeps live/bucket counts balanced.
        assert_eq!(
            classes.reserve_dma_map(1, 0x10, 0x20, 1, 0x1000, 1, 0x10_0000, 0x1_0000),
            Ok(())
        );
        assert_eq!(classes.dma_maps_live, 1);
        assert_eq!(classes.dma_maps_pending, 0);
        assert!(classes.dma_maps_active_may_ref(1, 0x10));
        assert!(classes.dma_maps_active_may_ref(1, 0x20));
        assert!(!classes.dma_maps_active_may_ref(2, 0x99));
        classes.cancel_dma_map(1, 0x10, 0x10_0000);
        assert_eq!(classes.dma_maps_live, 0);
        assert!(!classes.dma_maps_active_may_ref(1, 0x10));

        // 2) Active record -> unrelated handle skips; partial & full consume stay exact.
        let rec = DmaMapRecord {
            client: 1,
            dma: 0x10,
            memory: 0x20,
            resolved_mem: 0x30,
            gpu: 1,
            space_pdb: 0x1000,
            space_id: 1,
            va: 0x20_0000,
            size: 0x2_0000,
            phys_gpu: 1,
            phys_size: 0x2_0000,
            phys_backing: None,
            pending_cleanup: false,
            hw_mapped: true,
            mem_mapper_cleanup: false,
            dma_sparse: false,
        };
        assert!(classes.record_dma_map(rec).unwrap().is_none());
        assert_eq!(classes.dma_maps_live, 1);
        assert_eq!(classes.dma_maps_pending, 0);
        assert!(classes.dma_maps_active_may_ref(1, 0x10));
        assert!(classes.dma_maps_active_may_ref(1, 0x20));
        assert!(classes.dma_maps_active_may_ref(1, 0x30));
        assert!(!classes.dma_maps_active_may_ref(2, 0x40));

        // Partial consume keeps live == 1 and active refs alive.
        let (_, full) = classes
            .consume_dma_map(1, 0x10, 0x20, 0x20_0000, 0x1_0000)
            .unwrap();
        assert!(!full);
        assert_eq!(classes.dma_maps_live, 1);
        assert!(classes.dma_maps_active_may_ref(1, 0x30));

        // Demoting to pending_cleanup transitions pending 0 -> 1 and clears active refs.
        let rem = classes.find_dma_map(1, 0x10, 0x20, 0x21_0000).unwrap();
        assert!(classes.demote_dma_map_pending(&rem, rem.size, true));
        assert_eq!(classes.dma_maps_live, 1);
        assert_eq!(classes.dma_maps_pending, 1);
        assert!(!classes.dma_maps_active_may_ref(1, 0x10));
        assert!(!classes.dma_maps_active_may_ref(1, 0x20));
        assert!(!classes.dma_maps_active_may_ref(1, 0x30));

        // Clearing the pending record brings live & pending back to 0.
        let idx = classes
            .dma_maps
            .iter()
            .position(Option::is_some)
            .expect("pending record present");
        assert!(classes.dma_map_clear(idx).is_some());
        assert_eq!(classes.dma_maps_live, 0);
        assert_eq!(classes.dma_maps_pending, 0);

        // 2b) Valid `hDma == 0` mappings (accepted by `map_memory_dma`) stay discoverable,
        // bindable, cancelable, and consumable via conservative scan while non-zero keys remain O(1).
        assert!(!classes.dma_maps_active_may_ref(1, 0));
        assert_eq!(
            classes.reserve_dma_map(1, 0, 0x20, 1, 0x1000, 1, 0x30_0000, 0x1_0000),
            Ok(())
        );
        assert!(classes.dma_maps_active_may_ref(1, 0));
        classes.cancel_dma_map(1, 0, 0x30_0000);
        assert_eq!(classes.dma_maps_live, 0);
        assert!(!classes.dma_maps_active_may_ref(1, 0));

        let zero_dma_rec = DmaMapRecord {
            client: 1,
            dma: 0,
            memory: 0x21,
            resolved_mem: 0x31,
            gpu: 1,
            space_pdb: 0,
            space_id: 0,
            va: 0x40_0000,
            size: 0x1_0000,
            phys_gpu: 1,
            phys_size: 0x1_0000,
            phys_backing: None,
            pending_cleanup: false,
            hw_mapped: true,
            mem_mapper_cleanup: false,
            dma_sparse: false,
        };
        assert!(classes.record_dma_map(zero_dma_rec).unwrap().is_none());
        assert!(classes.dma_maps_active_may_ref(1, 0));
        assert!(classes.dma_maps_active_may_ref(1, 0x21));
        assert!(!classes.dma_maps_active_may_ref(1, 0x99));
        classes.bind_dma_map_space(1, 0, 0x21, 0x40_0000, 0x2000, 2);
        let found_zero = classes.find_dma_map(1, 0, 0x21, 0x40_0000).unwrap();
        assert_eq!(found_zero.space_pdb, 0x2000);
        assert_eq!(found_zero.space_id, 2);
        let (consumed_zero, full_zero) = classes
            .consume_dma_map(1, 0, 0x21, 0x40_0000, 0x1_0000)
            .unwrap();
        assert_eq!(consumed_zero.memory, 0x21);
        assert!(full_zero);
        assert_eq!(classes.dma_maps_live, 0);
        assert!(!classes.dma_maps_active_may_ref(1, 0));

        // 3) UserSharedDataPoll live counter tracks insert cleanly.
        assert_eq!(classes.user_shared_data_polls_live, 0);
        assert!(classes.find_user_shared_data_poll(1, 0xde01).is_none());
        assert_eq!(
            classes.insert_user_shared_data_poll(1, 0xde01, 1, 0x5),
            Ok(())
        );
        assert_eq!(classes.user_shared_data_polls_live, 1);
        assert_eq!(
            classes.find_user_shared_data_poll(1, 0xde01),
            Some((1, 0x5))
        );
    }

    #[test]
    fn find_device_survives_same_key_memory_and_zero_hdma_is_indexed_for_placement() {
        let mut classes: GpuClasses<64> = GpuClasses::new();
        let client = 0xc1d0_0001;
        let dev_h = 0x8001;
        let gpu_id = 0x0b00;
        let pdb_a = PageDir {
            address: 0x1000_0000,
            entries: 1024,
            sysmem: false,
        };
        let pdb_b = PageDir {
            address: 0x2000_0000,
            entries: 1024,
            sysmem: false,
        };

        let dev_entry = Entry {
            client,
            handle: dev_h,
            parent: client,
            kind: Kind::Device,
            gpu_id,
            instance: 0,
            cache_instance: None,
            watchdog: crate::rmapi::providers::kernel_rc::Requests::default(),
            resource_locks: [0; 3],
            va_mode: 0,
            va_plain: false,
            default_va_geometry: false,
            dma_offset: 0,
            dma_limit: 0,
            default_pdb: Some(pdb_a),
            default_space_id: 77,
            ctxdma_flags: 0,
            ctxdma_offset: 0,
            ctxdma_limit: 0,
            is_notifier: false,
        };
        assert!(classes.insert_entry(dev_entry).is_ok());
        // Insert a newer Memory entry sharing `(client, dev_h)` (as a native FD import over a
        // forwarded Device mirror can produce). `entry_index` chains newest first, so plain
        // `find()` sees the Memory entry, while all 5 Device lookup paths must still find Device.
        assert!(classes
            .insert_entry(Entry {
                kind: Kind::Memory,
                default_pdb: None,
                default_space_id: 0,
                ..dev_entry
            })
            .is_ok());
        assert!(classes.entry_index.is_active());
        assert_eq!(
            classes.find(client, dev_h).map(|e| e.kind),
            Some(Kind::Memory)
        );
        assert_eq!(classes.device_default_space_id(client, dev_h), 77);
        assert_eq!(classes.resolve_space_id(client, 0, dev_h, 0), 77);
        assert_eq!(classes.device_default_directory(client, dev_h), Some(pdb_a));
        assert_eq!(
            classes.resolve_space_page_dir_checked_with_gpu(client, 0, dev_h, 0),
            Ok(Some((gpu_id, pdb_a)))
        );
        assert_eq!(
            classes.set_device_default_directory(client, dev_h, Some(pdb_b)),
            status::OK
        );
        assert_eq!(classes.device_default_directory(client, dev_h), Some(pdb_b));

        // Zero-hDma mapping committed in root A must appear as an occupied extent for a
        // same-client zero-hDma placement query in root B, without duplicates in root A.
        let rec = DmaMapRecord {
            client,
            dma: 0,
            memory: 0x5001,
            resolved_mem: 0x5001,
            gpu: gpu_id,
            space_pdb: pdb_a.address,
            space_id: 101,
            va: 0x4000_0000,
            size: 0x20_0000,
            phys_gpu: gpu_id,
            phys_size: 0x20_0000,
            phys_backing: None,
            pending_cleanup: false,
            hw_mapped: false,
            mem_mapper_cleanup: false,
            dma_sparse: false,
        };
        assert!(classes.dma_map_push(rec).is_some());
        assert!(classes.dma_maps_by_dma.is_active());

        let mut extents_root_b = std::vec::Vec::new();
        assert!(push_matching_dma_maps_in(
            &classes.dma_maps,
            classes.dma_maps_live,
            &classes.dma_maps_by_sid,
            classes.dma_maps_sid_live,
            &classes.dma_maps_by_pdb,
            classes.dma_maps_pdb_live,
            &classes.dma_maps_by_dma,
            classes.dma_maps_dma_live,
            classes.dma_maps_nosid_pdb_live,
            true,
            gpu_id,
            pdb_b.address,
            202,
            Some((client, 0)),
            &mut |ext| {
                extents_root_b.push(ext);
                true
            },
        ));
        assert_eq!(
            extents_root_b,
            std::vec![memory::Extent {
                base: 0x4000_0000,
                last: 0x401f_ffff,
            }]
        );

        let mut extents_root_a = std::vec::Vec::new();
        assert!(push_matching_dma_maps_in(
            &classes.dma_maps,
            classes.dma_maps_live,
            &classes.dma_maps_by_sid,
            classes.dma_maps_sid_live,
            &classes.dma_maps_by_pdb,
            classes.dma_maps_pdb_live,
            &classes.dma_maps_by_dma,
            classes.dma_maps_dma_live,
            classes.dma_maps_nosid_pdb_live,
            true,
            gpu_id,
            pdb_a.address,
            101,
            Some((client, 0)),
            &mut |ext| {
                extents_root_a.push(ext);
                true
            },
        ));
        assert_eq!(extents_root_a.len(), 1);
    }
}
