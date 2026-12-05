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
use crate::rmapi::memory::{self, Backing, Extent, OsMemory, VideoRegion};
use crate::rmapi::providers::bif::{self, Atomics};
use crate::rmapi::providers::class_db::{self, DisplayFuse, Stage};
use crate::rmapi::providers::kernel_bus::{self, Chipset};
use crate::rmapi::providers::kernel_ce::{self, CeMapping};
use crate::rmapi::providers::kernel_rc::{self, Requests, Watchdog};
use crate::rmapi::server::{ObjectRef, Objects, Scope};
use crate::rmapi::slab::{DefaultAlloc, RmAlloc, Slab};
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
pub const CLASS_AMPERE_SMC_PARTITION_REF: u32 = 0xc637;
pub const CLASS_AMPERE_SMC_EXEC_PARTITION_REF: u32 = 0xc638;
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
pub const CMD_GPU_QUERY_ECC_CONFIGURATION: u32 = 0x2080_0133;
pub const CMD_GPU_GET_OEM_BOARD_INFO: u32 = 0x2080_013f;
pub const CMD_GPU_GET_INFOROM_OBJECT_VERSION: u32 = 0x2080_014b;
pub const CMD_GPU_GET_INFOROM_IMAGE_VERSION: u32 = 0x2080_0156;
pub const CMD_GPU_VALIDATE_INFOROM: u32 = 0x2080_0157;
pub const CMD_GPU_GET_ENGINES_V2: u32 = 0x2080_018d;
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
    CMD_GPU_GET_ENGINES_V2,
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
    ctrl_ext::CMD_DEV_BIF_GET_DMA_BASE_SYSMEM_ADDR,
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
    ctrl_ext5::CMD_DEV_FIFO_1109,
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
    /// BAR0 0x1373a0 and 0x21c04 as the attach-time fuse query of the display engines read
    /// them; `None` while the driver has not read them from the GPU.
    pub display_fuse: Option<DisplayFuse>,
    /// Whether the missing-engine sweep of PreInit has been applied to the class database.
    pub swept: bool,
    /// The copy-engine topology (`providers::kernel_ce`).
    pub ce: CeState,
    /// The framebuffer range the physical memory allocator manages, once the memory
    /// manager's heap exists (`rmapi::memory`); `None` leaves video memory unavailable.
    pub video: Option<VideoRegion>,
    /// The die's framebuffer in bytes, where the legacy (pre-GSP) bring-up measured it; 0
    /// when unknown.
    pub vram_bytes: u64,
    /// PCI BAR bases and sizes from probe (`0x20801803`).
    pub bars: Option<PciBars>,
    /// GV100 GPC/TPC floorsweeping masks read at attach (`0x2080122a`, `0x2080122b`, `0x20803801`).
    pub gr_fs: Option<GrFloorsweeping>,
    /// Hardware FBPA/L2 ECC enabled state from `0x9a050c` bit 0 (`NV_PFB_FBPA_ECC_CONTROL`).
    pub ecc_enabled: bool,
    /// Active GV100 NVLink link bitmask from `NV_PNVL_LINK_STATE` (`0xa10000 + 0x8000 * i`,
    /// bits `[7:0] == 3` ACTIVE). 0 on single-GPU VFIO / PCIe; 0x3f on 8-GPU SXM2 NVLink.
    pub active_nvlink_mask: u32,
    /// Per-link live GV100 NVLink 2.0 topology (`active`, `remote_gpu_id`, `remote_link`).
    pub nvlink_links: [crate::gpu::nvlink::NvlinkLiveLinkInfo; 6],
    /// GPU core temperature in Celsius from `NV_THERM_I2CS_SENSOR_00` (`0x20400`).
    pub temp_celsius: i32,
    /// `gpu+0x915` (GPU initialized / attached on hardware, used by `0x208001b2` `_nv057839rm`).
    pub gpu_initialized: bool,
    /// Hardware SHA-1 GPU UUID computed from `0x2125c..0x21274` + `0x0` + `0xa00` (`_nv048788rm`).
    pub uuid: [u8; 16],
    /// Live VBIOS revision from PROM BIT `'B'` (`BIOSDATA`) token (e.g. `0x8800_8000` + `0x01`).
    pub bios_version: u32,
    pub bios_oem_version: u8,
    /// Live clock frequencies (kHz), GPU utilization (%), and board power (mW) refreshed at 1 Hz.
    pub live_gpc_khz: u32,
    pub live_xbar_khz: u32,
    pub live_sys_khz: u32,
    pub live_nvd_khz: u32,
    pub live_mclk_khz: u32,
    pub live_power_mw: u32,
    pub power_limit_mw: u32,
    pub live_gpu_util_pct: u32,
    pub live_mem_util_pct: u32,
    pub live_volt_uv: u32,
    /// Live BAR0 GV100 FBPA DRAM ECC counters refreshed at 1 Hz.
    pub live_ecc_dram_sbe: u64,
    pub live_ecc_dram_dbe: u64,
    pub live_ecc_per_fbpa_sbe: [u16; 16],
    pub live_ecc_per_fbpa_dbe: [u16; 16],
    pub props: GpuProps,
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
}

/// Bytes and words of the GPU object that no routine of this driver produces. The values a
/// GV100 has after the original's constructors are the defaults (all zero); the oracle
/// varies each to pin the handler logic.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GpuProps {
    /// GPU+0xe00 (IS_VIRTUAL).
    pub is_virtual: bool,
    /// GPU+0x4de6 (passthrough).
    pub passthru: bool,
    /// GPU+0x4de3, +0x4de4, +0x4de5, +0x90e, +0x4de2: simulation and emulation properties.
    /// On hardware `_nv030643rm` derives them from BAR0 0x1070 during the attach.
    pub simulation: [bool; 5],
    /// GPU+0xd38, the fourth field of 0x20801701. No attach routine writes it.
    pub subrevision: u8,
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
    pub inforom_build_date: u32,
    pub inforom_img_version: [u8; 16],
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
            passthru: false,
            simulation: [false; 5],
            subrevision: 0,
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
            rc_clean_err_hist: [0; 2],
            perf_flag_337: false,
            last_mmu_fault_valid: false,
            last_mmu_fault_info: 0,
            hwpm: crate::gpu::hwpm::HwpmState::new(),
            inforom_valid: false,
            inforom_build_date: 0,
            inforom_img_version: [0; 16],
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

    /// Applies a live SPI/PROM InfoROM snapshot into this GPU's compact RM cache.
    pub fn apply_inforom(&mut self, ir: &crate::gpu::inforom_spi::LiveInfoRom) {
        if !ir.valid {
            return;
        }
        self.inforom_valid = true;
        let _ = ir.format_image_version(&mut self.inforom_img_version);
        if let Some(obd) = ir.obd {
            self.inforom_build_date = obd.build_date;
            self.inforom_serial = obd.serial_number;
            self.inforom_part = obd.part_number;
        }
    }
}

impl Default for GpuProps {
    fn default() -> Self {
        Self::new()
    }
}

impl GpuFacts {
    pub const fn new(boot0: u32, device_id: u32, subsystem_id: u32, revision: u8) -> Self {
        Self {
            boot0,
            pci_device_id: device_id,
            pci_subsystem_id: subsystem_id,
            pci_revision: revision as u32,
            display_fuse: None,
            swept: false,
            ce: CeState::NotLoaded,
            video: None,
            vram_bytes: 0,
            bars: None,
            gr_fs: None,
            ecc_enabled: false,
            active_nvlink_mask: 0,
            nvlink_links: [crate::gpu::nvlink::NvlinkLiveLinkInfo {
                active: false,
                remote_gpu_id: 0,
                remote_link: 0,
            }; 6],
            temp_celsius: 30,
            gpu_initialized: false,
            uuid: [0; 16],
            bios_version: 0x8800_4300,
            bios_oem_version: 0x03,
            live_gpc_khz: 0x0013_af10,  // 1290 MHz
            live_xbar_khz: 0x0012_c4b0, // 1230 MHz
            live_sys_khz: 0x0012_4f80,  // 1200 MHz
            live_nvd_khz: 0x0011_bb10,  // 1162 MHz
            live_mclk_khz: 0x000d_63bc, // 877.5 MHz
            live_power_mw: 0,           // 0 = no live PMGR/INA3221 telemetry yet
            power_limit_mw: crate::rmapi::nvml_ctrl::PMGR_PWR_LIMIT_DEFAULT_MW,
            live_gpu_util_pct: 0,
            live_mem_util_pct: 0,
            live_volt_uv: 830_000, // 0.83 V VBIOS boot voltage
            live_ecc_dram_sbe: 0,
            live_ecc_dram_dbe: 0,
            live_ecc_per_fbpa_sbe: [0; 16],
            live_ecc_per_fbpa_dbe: [0; 16],
            props: GpuProps::new(),
        }
    }
    /// State of the class database, when its inputs are known. After the sweep the display
    /// fuse decides which records are left; without a read of it the list is unavailable.
    pub fn class_stage(&self) -> Option<Stage> {
        if !self.swept {
            return Some(Stage::Constructed);
        }
        let fuse = self.display_fuse?;
        Some(match self.ce {
            CeState::Loaded(mapping) => kernel_ce::stage(fuse, &mapping),
            // With the mapping unknown the class list is taken as unaffected, which holds
            // unless every copy engine is stubbed.
            CeState::NotLoaded | CeState::Unknown => Stage::Swept(fuse),
        })
    }
    /// The class database the engine table is built from; unknown on GV100 when the copy-engine
    /// registers were not read. Maxwell/Pascal fall back to `Stage::Swept(fuse)`.
    pub fn engine_stage(&self) -> Option<Stage> {
        if self.swept && self.ce == CeState::Unknown && self.is_gv100() {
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
    /// The chip the commands of this module were established for.
    pub fn is_gv100(&self) -> bool {
        let [architecture, implementation, _] = self.arch();
        (architecture, implementation) == (0x140, 0)
    }
    /// A Maxwell GM10x GPU: MMU v1 with a 40-bit address space (hwtest 16
    /// follow-up: the CUDA VA space and instance-block PDB words follow this).
    pub fn is_gm10x(&self) -> bool {
        self.arch()[0] == 0x110
    }
    /// Any pre-GSP GPU (Maxwell GM10x/GM20x, Pascal GP100..GP108, Volta GV100).
    pub fn is_pre_gsp(&self) -> bool {
        matches!(self.arch()[0], 0x110 | 0x120 | 0x130 | 0x140)
    }
    /// An Ampere GA10x GPU (GA102..GA107), driven through GSP-RM.
    pub fn is_ga10x(&self) -> bool {
        let [architecture, implementation, _] = self.arch();
        architecture == 0x170 && implementation >= 2
    }
    /// Any Turing–Blackwell GPU driven through GSP-RM (`TU10x`/`TU11x`, `GA100`/`GA10x`,
    /// `AD10x`, `GH100`, `GB10x`/`GB20x`).
    pub fn is_gsp_rm(&self) -> bool {
        matches!(
            self.arch()[0],
            0x160 | 0x170 | 0x180 | 0x190 | 0x1a0 | 0x1b0
        )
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
}

impl SystemProps {
    pub const fn new() -> Self {
        Self {
            memop: false,
            fabric: [false; 3],
            cc: [false; 4],
            grid_supported: false,
            chipset: Chipset::new(),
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

/// 0x20800110 `NV2080_CTRL_CMD_GPU_GET_NAME_STRING` (`_nv057825rm` [A], 132 bytes).
pub fn gpu_name_string(gpu: &GpuFacts, params: &mut [u8]) -> NvStatus {
    let flags = get(params, 0);
    let name: &[u8] = match gpu.pci_device_id >> 16 {
        0x1db5 => b"Tesla V100-SXM2-32GB",
        0x1db1 => b"Tesla V100-SXM2-16GB",
        0x1db4 => b"Tesla V100-PCIE-16GB",
        0x1db6 => b"Tesla V100-PCIE-32GB",
        0x1db8 => b"Tesla V100-SXM3-32GB",
        0x1d81 => b"NVIDIA TITAN V",
        0x1dba => b"Quadro GV100",
        _ => {
            let arch = (gpu.boot0 >> 20) & 0x1ff;
            match arch {
                0x110..=0x11f => b"NVIDIA Maxwell GM10x",
                0x120..=0x12f => b"NVIDIA Maxwell GM20x",
                0x130 => b"Tesla P100",
                0x131..=0x13f => b"NVIDIA Pascal GP10x",
                0x140..=0x14f => b"Tesla V100",
                0x160..=0x16f => b"NVIDIA Turing GPU",
                0x170 => b"NVIDIA A100",
                0x171..=0x17f => b"NVIDIA Ampere GA10x",
                0x190..=0x19f => b"NVIDIA Ada Lovelace AD10x",
                0x180..=0x18f => b"NVIDIA H100",
                0x1a0..=0x1bf => b"NVIDIA Blackwell GPU",
                _ => b"Tesla V100",
            }
        }
    };
    for byte in &mut params[4..132] {
        *byte = core::hint::black_box(0);
    }
    match flags {
        0 => {
            for (index, &byte) in name.iter().enumerate() {
                params[4 + index] = byte;
            }
            status::OK
        }
        1 => {
            for (index, &byte) in name.iter().enumerate() {
                params[4 + 2 * index] = byte;
                params[4 + 2 * index + 1] = 0;
            }
            status::OK
        }
        _ => status::INVALID_ARGUMENT,
    }
}

/// 0x20800111 `NV2080_CTRL_CMD_GPU_GET_SHORT_NAME_STRING` (`_nv057842rm` [A], 64 bytes).
pub fn gpu_short_name_string(boot0: u32, params: &mut [u8]) -> NvStatus {
    clear(params);
    let arch = (boot0 >> 20) & 0x1ff;
    let short: &[u8] = match arch {
        0x110..=0x11f => b"GM10x",
        0x120..=0x12f => b"GM20x",
        0x130 => b"GP100",
        0x131..=0x13f => b"GP10x",
        0x140..=0x14f => b"GV100GL-A",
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

/// 0x20800102 `NV2080_CTRL_CMD_GPU_GET_INFO_V2` (`_nv057817rm` -> `_nv029324rm`, 564 bytes).
pub fn gpu_info_v2(params: &mut [u8]) -> NvStatus {
    gpu_info_v2_with_pdi(0x0000_d2c3_d23f_25ce, params)
}

/// 0x20800102 `NV2080_CTRL_CMD_GPU_GET_INFO_V2` with explicit 48-bit GPU PDI.
pub fn gpu_info_v2_with_pdi(pdi: u64, params: &mut [u8]) -> NvStatus {
    let count = get(params, 0) as usize;
    if count == 0 || count > 70 {
        return status::INVALID_ARGUMENT;
    }
    for i in 0..count {
        let idx = get(params, 4 + 8 * i) & 0x7fff_ffff;
        let val = match idx {
            0x11 | 0x31 | 0x37 => 1,
            0x23 => pdi as u32,
            0x24 => (pdi >> 32) as u32,
            0x22 | 0x27 | 0x2a | 0x2d | 0x3a | 0x3b | 0x3c | 0x3d | 0x3e | 0x44 => 0,
            _ => return status::INVALID_ARGUMENT,
        };
        put(params, 8 + 8 * i, val);
    }
    status::OK
}

fn bus_info_lookup(gpu_id: u32, idx: u32) -> Option<u32> {
    let domain = gpu_id >> 16;
    let bus = (gpu_id >> 8) & 0xff;
    let slot = gpu_id & 0xff;
    Some(match idx {
        0x0 => 3,            // PCIe
        0x2 => 0,            // CAPS
        0x3 => 0x0445_4103,  // PCIE_GEN_INFO (Gen3 x16)
        0x6 => 0x057a_3903,  // PCIE_GPU_LINK_CAPS
        0x7 => 0x1103_0100,  // PCIE_GEN2_INFO
        0xb => 5,            // PCIE_GPU_LINK_AER
        0xf => bus,          // BUS_NUMBER
        0x10 => slot,        // DEVICE_NUMBER
        0x2c => domain,      // DOMAIN_NUMBER
        0x2d => 0x0022_2000, // PCIE_LINK_WIDTH / SPEED
        _ => return None,
    })
}

/// 0x20801823 `NV2080_CTRL_CMD_BUS_GET_INFO_V2` (`_nv057427rm` -> `_nv029319rm` [D], 420 bytes).
pub fn bus_info_v2(gpu_id: u32, params: &mut [u8]) -> NvStatus {
    let count = get(params, 0) as usize;
    if count == 0 || count > 0x33 {
        return status::INVALID_ARGUMENT;
    }
    for i in 0..count {
        let idx = get(params, 4 + 8 * i);
        let Some(val) = bus_info_lookup(gpu_id, idx) else {
            return status::INVALID_ARGUMENT;
        };
        put(params, 8 + 8 * i, val);
    }
    status::OK
}

/// 0x20801802 `NV2080_CTRL_CMD_BUS_GET_INFO` (v1 converter, 16-byte top params +
/// `count * 8` nested list of `(index, data)` pairs).
#[inline(never)]
pub fn bus_info_v1(gpu_id: u32, params: &[u8], nested: &mut [u8]) -> NvStatus {
    if params.len() < 16 {
        return status::INVALID_PARAM_STRUCT;
    }
    let count = get(params, 0) as usize;
    let list_ptr = u64::from(get(params, 8)) | (u64::from(get(params, 12)) << 32);
    if list_ptr == 0 || count == 0 || count > 0x33 || nested.len() < 8 * count {
        return status::INVALID_ARGUMENT;
    }
    for i in 0..count {
        let idx = get(nested, 8 * i);
        let Some(val) = bus_info_lookup(gpu_id, idx) else {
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
pub fn fb_info_v2_with_usable(
    bars: &PciBars,
    usable_vram_bytes: u64,
    allocated_vram_bytes: u64,
    params: &mut [u8],
) -> NvStatus {
    let count = get(params, 0) as usize;
    if count == 0 || count > 128 {
        return status::INVALID_ARGUMENT;
    }
    let ram_kib = if usable_vram_bytes >= (1u64 << 30) {
        (usable_vram_bytes >> 10) as u32
    } else if bars.bar1_size >= (1u64 << 30) {
        (bars.bar1_size >> 10) as u32
    } else {
        0x200_0000 // 32 GiB in KiB
    };
    let heap_kib = ram_kib.saturating_sub(0x4_4780);
    let free_kib = heap_kib.saturating_sub((allocated_vram_bytes >> 10) as u32);
    let bar1_kib = if bars.bar1_size >= (1u64 << 20) {
        (bars.bar1_size >> 10) as u32
    } else {
        0x200_0000
    };
    let bar1_avail_kib = bar1_kib.saturating_sub(2048);
    for i in 0..count {
        let idx = get(params, 4 + 8 * i);
        let val = match idx {
            0x5 => bar1_kib,
            0x6 | 0x1d => bar1_avail_kib,
            0x7 => 0,
            0x8 => ram_kib,
            0x9 => heap_kib,
            0x16 => free_kib,
            0xb => 0x1000, // 4096-bit HBM2 bus width
            0xd => 0xf,    // HBM2
            0x10 | 0x17 | 0x18 | 0x30 | 0x32 | 0x33 | 0x34 | 0x36 | 0x3a => 0,
            0x19 => 8,         // FBP / partition count
            0x1a => 0xff,      // active LTC mask
            0x1b => 0x60_0000, // 6 MiB L2 cache
            0x22 => 0x10,      // compbit backing store
            0x23 => 0x40,      // page size / stride
            0x3b => 0xffff_ffff,
            _ => return status::INVALID_ARGUMENT,
        };
        put(params, 8 + 8 * i, val);
    }
    status::OK
}

/// The client heap of a GM10x die as `NV2080_CTRL_CMD_FB_GET_INFO_V2` reports it, in KiB.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Gm10xHeapKib {
    /// `HEAP_SIZE` / `MAPPABLE_HEAP_SIZE`: the client region.
    pub size: u32,
    /// `HEAP_FREE`.
    pub free: u32,
    /// `LARGEST_FREE_REGION_SIZE_KB`.
    pub largest_free: u32,
}

/// 0x20801303 `NV2080_CTRL_CMD_FB_GET_INFO_V2` on a GM10x die (Tesla M10 GM107: 8 GiB GDDR5,
/// 128-bit, 2 FBPs, 2 MiB L2). Every index 0x00..=0x40 answers like stock 580.196 does: the
/// constants are the values it returned on all four M10 dies (`scripts/fbinfo_probe.py`,
/// 2026-12-05, identical per die); the V100 table (HBM2, 4096-bit, 6 MiB L2, 8 FBPs) answered
/// before, and indices it lacked failed the whole call. Sizes come from this die: RAM from
/// `ram_kib`, BAR1 from the BAR, the heap from the client region.
pub fn fb_info_v2_gm10x(
    bars: &PciBars,
    ram_kib: u32,
    heap: Gm10xHeapKib,
    params: &mut [u8],
) -> NvStatus {
    let count = get(params, 0) as usize;
    if count == 0 || count > 128 {
        return status::INVALID_ARGUMENT;
    }
    let bar1_kib = (bars.bar1_size >> 10).min(u64::from(u32::MAX)) as u32;
    let bar1_avail_kib = bar1_kib.saturating_sub(2048);
    for i in 0..count {
        let val = match get(params, 4 + 8 * i) {
            0x02 => 0x8000,                      // DRAM_PAGE_STRIDE
            0x04 | 0x19 | 0x22 | 0x35 => 2, // PARTITION_COUNT, FBP_COUNT, LTC_COUNT, ECC_STATUS_SIZE
            0x05 => bar1_kib,               // BAR1_SIZE
            0x06 => 0x2_0000,               // BANK_SWIZZLE_ALIGNMENT
            0x07 | 0x08 => ram_kib,         // RAM_SIZE, TOTAL_RAM_SIZE
            0x09 | 0x0a => heap.size,       // HEAP_SIZE, MAPPABLE_HEAP_SIZE
            0x0b => 128,                    // BUS_WIDTH
            0x0c => 7,                      // RAM_CFG
            0x0d => 8,                      // RAM_TYPE: GDDR5
            0x0e | 0x2a | 0x2f => 1, // BANK_COUNT, ALLOW_PAGE_RETIREMENT, FORCED_BAR1_64KB_MAPPING
            0x12 => heap.largest_free, // LARGEST_FREE_REGION_SIZE_KB
            0x14 | 0x1a => 3,        // PARTITION_MASK, FBP_MASK
            0x15 => 1024,            // VISTA_RESERVED_HEAP_SIZE
            0x16 => heap.free,       // HEAP_FREE
            0x1b => 0x20_0000,       // L2CACHE_SIZE: 2 MiB
            0x1c => 6,               // MEMORYINFO_VENDOR_ID
            0x1d | 0x1f => bar1_avail_kib, // BAR1_AVAIL_SIZE, BAR1_MAX_CONTIGUOUS_AVAIL_SIZE
            0x20 => ram_kib.saturating_sub(128), // USABLE_RAM_SIZE
            0x23 => 8,               // LTS_COUNT
            0x29 => 0x1000_0000,     // SUSPEND_RESUME_RSVD_SIZE
            0x3b => 0xffff_ffff,     // NUMA_NODE_ID: none
            0x00..=0x40 => 0,
            _ => return status::INVALID_ARGUMENT,
        };
        put(params, 8 + 8 * i, val);
    }
    status::OK
}

/// Answers `HEAP_SIZE` (0x09) and `HEAP_FREE` (0x16) of a `NV2080_CTRL_CMD_FB_GET_INFO_V2` reply
/// from the client heap the VRAM allocator places in (`region`, `used` bytes allocated in it),
/// as the GSP path does: the fixed V100 reserve made CUDA report up to 240 MiB free on a full
/// GM107 die (cuMemGetInfo free > 0 while every cuMemAlloc failed).
pub fn fb_info_v2_client_heap(region: Extent, used: u64, params: &mut [u8]) {
    let heap = region.last.saturating_sub(region.base).saturating_add(1);
    let heap_kib = (heap >> 10).min(u64::from(u32::MAX)) as u32;
    let free_kib = (heap.saturating_sub(used) >> 10).min(u64::from(u32::MAX)) as u32;
    let count = (get(params, 0) as usize).min(128);
    for i in 0..count {
        match get(params, 4 + 8 * i) {
            0x9 => put(params, 8 + 8 * i, heap_kib),
            0x16 => put(params, 8 + 8 * i, free_kib),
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
        (0x110, _) => (1, 0x500), // GM10x (SM 5.0)
        (0x120, _) => (1, 0x502), // GM20x (SM 5.2)
        (0x130, 0) => (1, 0x600), // GP100 (SM 6.0)
        (0x130, _) => (1, 0x601), // GP102..GP108 (SM 6.1)
        _ => (2, 0x700),          // GV100 (SM 7.0)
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
    let count = get(params, 0) as usize;
    let list_ptr = u64::from(get(params, 8)) | (u64::from(get(params, 12)) << 32);
    if list_ptr == 0 || count == 0 || count > 0x3a || nested.len() < 8 * count {
        return status::INVALID_ARGUMENT;
    }
    let gpc_count = fs.gpc_mask.count_ones();
    let mut tpc_count = 0u32;
    for &mask in fs.tpc_masks.iter().take(gpc_count as usize) {
        tpc_count += mask.count_ones();
    }
    let (sms_per_tpc, sm_version) = gr_arch_sm_params(arch);
    let sm_count = tpc_count * sms_per_tpc;
    for i in 0..count {
        let idx = get(nested, 8 * i);
        if idx > 0x39 {
            return status::INVALID_ARGUMENT;
        }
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
        put(nested, 8 * i + 4, val);
    }
    status::OK
}

/// 0x20801227 `NV2080_CTRL_CMD_GR_GET_CAPS_V2` (`_nv058160rm` [D], 48 bytes).
pub fn gr_caps_v2(params: &mut [u8]) -> NvStatus {
    const GV100_GR_CAPS: [u8; 23] = [
        0xb0, 0x2e, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x10, 0x01, 0x08, 0x00,
        0x10, 0x10, 0x00, 0x80, 0x00, 0x04, 0x80, 0x00,
    ];
    for (i, &b) in GV100_GR_CAPS.iter().enumerate() {
        params[i] = b;
    }
    params[0x28] = 1;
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
                    let base = usize::from(num_sm) * 18;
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
    params[0x2400] = (num_sm & 0xff) as u8;
    params[0x2401] = (num_sm >> 8) as u8;
    params[0x2402] = (num_tpc & 0xff) as u8;
    params[0x2403] = (num_tpc >> 8) as u8;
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

/// Architecture-aware `0x20802a0a` (`NV2080_CTRL_CMD_CE_GET_ALL_CAPS`, 136 bytes):
/// - Maxwell (`0x110`/`0x120`): matches stock 580.178.04 `NV2080_CTRL_CE_CAPS` (no
///   `BL_SIZE_GT_64K`): async CE = `0x0360` (`SYSMEM | P2P | NONPIPELINED_BL | PIPELINED_BL`),
///   GRCE (CE2) = `0x0361` (`GRCE | 0x0360`), `present` from `mapping` (`0x05` on GM10x/GM206,
///   `0x07` on GM200/GM204; verified against bare-metal Tesla M10 recording in #245).
/// - Pascal (`0x130`): `BL_SIZE_GT_64K` (`0x80`) supported; GRCE0/1 = `0x01e3` (shared) or
///   `0x01e1`, async CE2 = `0x03e4` (`SYSMEM_READ`), async CE3 = `0x03e8` (`SYSMEM_WRITE`),
///   GP100 NVLink CEs 4..5 = `0x03f0`, `present` from `mapping` (#177).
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
            if arch[1] == 0 && active_nvlink_mask != 0 {
                present |= 0x3f;
            }
            if present == 0 {
                present = if arch[1] >= 7 { 0x05 } else { 0x0f };
            }
            for lce in 0..max_lce {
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
                    3 => 0x03e8,
                    _ => {
                        if active_nvlink_mask != 0 {
                            0x03f0
                        } else {
                            0x03e0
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
        _ => ce_all_caps(active_nvlink_mask, params),
    }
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
    ConfidentialCompute,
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
    /// VA mode of a device (`NV_DEVICE_ALLOCATION_VAMODE_*`).
    pub va_mode: u32,
    /// A device made without VA flags and sizes: its default address space is the plain one.
    pub va_plain: bool,
}

/// Address spaces and ThirdPartyP2P objects a node can hold; a full table answers
/// INSUFFICIENT_RESOURCES where the original would allocate.
pub const VA_SPACES: usize = 256;
pub const P2P_OBJECTS: usize = 8;
pub const P2P_LINKS: usize = 32;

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

/// State of the GPU-bound objects, beside the resource server's handle database.
pub struct GpuClasses<const N: usize, A: RmAlloc = DefaultAlloc> {
    entries: Slab<Entry, N, A>,
    spaces: Slab<SpaceEntry, 0, A>,
    p2p: Slab<P2pEntry, 0, A>,
    p2p_links: Slab<P2pLinkEntry, 0, A>,
    /// Memory objects and their CPU mappings (`rmapi::memory`).
    pub memory: memory::Table<A>,
    /// Channel groups, context shares, channels and engine objects (`rmapi::channel`).
    pub channels: channel::Table<A>,
    /// OS event records and registered events (`rmapi::event`).
    pub events: event::Table<A>,
    /// Handles in the order the server destroyed them (the oracle comparison reads it).
    #[cfg(test)]
    pub destroyed: std::vec::Vec<u32>,
}

impl<const N: usize, A: RmAlloc> Default for GpuClasses<N, A> {
    fn default() -> Self {
        Self::new()
    }
}

impl<const N: usize, A: RmAlloc> GpuClasses<N, A> {
    pub const fn new() -> Self {
        Self {
            entries: Slab::new(),
            spaces: Slab::new(),
            p2p: Slab::new(),
            p2p_links: Slab::new(),
            memory: memory::Table::new(),
            channels: channel::Table::new_in(),
            events: event::Table::new(),
            #[cfg(test)]
            destroyed: std::vec::Vec::new(),
        }
    }
    pub fn find(&self, client: u32, handle: u32) -> Option<Entry> {
        self.entries
            .iter()
            .flatten()
            .find(|entry| entry.client == client && entry.handle == handle)
            .copied()
    }
    pub fn insert_entry(&mut self, entry: Entry) -> Result<(), NvStatus> {
        self.entries
            .insert(entry)
            .ok_or(status::INSUFFICIENT_RESOURCES)?;
        Ok(())
    }
    /// The first device bound to `gpu_id`, in table order.
    pub fn device_on(&self, gpu_id: u32) -> Option<Entry> {
        self.entries
            .iter()
            .flatten()
            .find(|entry| entry.kind == Kind::Device && entry.gpu_id == gpu_id)
            .copied()
    }
    pub fn len(&self) -> usize {
        self.entries.iter().flatten().count()
    }
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
    fn insert(&mut self, entry: Entry) -> NvStatus {
        match self.entries.insert(entry) {
            Some(_) => status::OK,
            None => status::INSUFFICIENT_RESOURCES,
        }
    }
    fn find_mut(&mut self, client: u32, handle: u32) -> Option<&mut Entry> {
        self.entries
            .iter_mut()
            .flatten()
            .find(|entry| entry.client == client && entry.handle == handle)
    }
    /// The control cache's GPU attribute of an object.
    pub fn cache_instance(&self, client: u32, handle: u32) -> Option<u8> {
        self.find(client, handle)?.cache_instance
    }
    /// The address space behind a 0x90f1 object.
    pub fn space(&self, client: u32, handle: u32) -> Option<VaSpace> {
        self.spaces
            .iter()
            .flatten()
            .find(|entry| entry.client == client && entry.handle == handle)
            .map(|entry| match entry.space {
                Constructed::New(space) => space,
                Constructed::DeviceDefault => VaSpace::DEVICE_DEFAULT,
            })
    }
    /// The page directory recorded for an address space (`None`: none, or no such space).
    pub fn page_directory(&self, client: u32, handle: u32) -> Option<PageDir> {
        self.spaces
            .iter()
            .flatten()
            .find(|entry| entry.client == client && entry.handle == handle)
            .and_then(|entry| entry.directory)
    }
    /// Records (or with `None` forgets) the page directory of an externally owned
    /// address space: what `gvaspaceExternalRootDirCommit` `_nv034568rm` and
    /// `gvaspaceExternalRootDirRevoke` `_nv034570rm` leave in the space. The UVM side
    /// calls this from its `set_page_directory` and `unset_page_directory`; a context
    /// share or a channel in the space needs the directory (`rmapi::channel`).
    pub fn set_page_directory(
        &mut self,
        client: u32,
        handle: u32,
        directory: Option<PageDir>,
    ) -> NvStatus {
        let Some(entry) = self
            .spaces
            .iter_mut()
            .flatten()
            .find(|entry| entry.client == client && entry.handle == handle)
        else {
            return status::OBJECT_NOT_FOUND;
        };
        match entry.space {
            Constructed::New(space) if space.externally_owned => {
                entry.directory = directory;
                status::OK
            }
            _ => status::INVALID_ARGUMENT,
        }
    }
    /// The device at or above an object.
    fn ancestor_device(&self, client: u32, handle: u32) -> Option<Entry> {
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
    /// The device above a device or subdevice entry.
    fn device_of(&self, entry: &Entry) -> Option<Entry> {
        match entry.kind {
            Kind::Device => Some(*entry),
            Kind::Subdevice => self.find(entry.client, entry.parent),
            _ => None,
        }
    }
    fn remove(&mut self, client: u32, handle: u32) -> Option<Entry> {
        for slot in self.spaces.iter_mut() {
            if slot.is_some_and(|entry| entry.client == client && entry.handle == handle) {
                *slot = None;
            }
        }
        for slot in self.p2p.iter_mut() {
            if slot.is_some_and(|entry| entry.client == client && entry.handle == handle) {
                *slot = None;
            }
        }
        for slot in self.p2p_links.iter_mut() {
            if slot.is_some_and(|entry| entry.client == client && entry.handle == handle) {
                *slot = None;
            }
        }
        self.entries
            .iter_mut()
            .find(|slot| slot.is_some_and(|entry| entry.client == client && entry.handle == handle))
            .and_then(Option::take)
    }
}

/// The other objects of a client as the channel classes look them up.
struct View<'a, A: RmAlloc> {
    entries: &'a [Option<Entry>],
    spaces: &'a [Option<SpaceEntry>],
    memory: &'a memory::Table<A>,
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
                    space: VaSpace::DEVICE_DEFAULT,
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
        let entry = self
            .spaces
            .iter()
            .flatten()
            .find(|entry| entry.client == client && entry.handle == handle)
            .ok_or(status::INVALID_STATE)?;
        Ok(SpaceInfo {
            handle,
            space: match entry.space {
                Constructed::New(space) => space,
                Constructed::DeviceDefault => VaSpace::DEVICE_DEFAULT,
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
        self.classes.insert(Entry {
            client: object.client,
            handle: object.handle,
            parent: object.parent,
            kind: Kind::Device,
            gpu_id,
            instance,
            cache_instance: self.gpus.instance_of(gpu_id).map(|instance| instance as u8),
            watchdog: Requests::default(),
            va_mode: get(params, 48),
            va_plain: flags == 0 && va_size == 0 && va_start == 0 && va_limit == 0,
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
            va_mode: 0,
            va_plain: false,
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
        if !self
            .gpus
            .facts_mut(device.gpu_id)
            .is_some_and(|facts| facts.boot0 != 0)
        {
            return status::NOT_SUPPORTED;
        }
        // hwtest 16 follow-up (stock 580 GM107 mmiotrace): a GM10x device gets
        // the MMU v1 space — 40-bit limit and Maxwell PDB words.
        let maxwell = self
            .gpus
            .facts_mut(device.gpu_id)
            .is_some_and(|facts| facts.is_gm10x());
        let default =
            (device.va_mode != 2 && device.va_plain).then_some(VaSpace::device_default(maxwell));
        if get(params, 0) == 3 && device.va_mode != 2 && !device.va_plain {
            return status::NOT_SUPPORTED;
        }
        let space = match vaspace::construct(params, device.va_mode, default.as_ref(), maxwell) {
            Ok(space) => space,
            Err(status) => return status,
        };
        let Some(slot) = self.classes.spaces.ensure_slot() else {
            return status::INSUFFICIENT_RESOURCES;
        };
        *slot = Some(SpaceEntry {
            client: object.client,
            handle: object.handle,
            space,
            directory: None,
        });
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
        let result = self.child(object, Kind::ThirdPartyP2p);
        if result != status::OK {
            self.classes.remove(object.client, object.handle);
        }
        result
    }

    /// 0x801806 on a device: the space named by the handle at +164, or the device's own.
    fn va_caps(&self, device: &Entry, params: &mut [u8]) -> NvStatus {
        let handle = get(params, 164);
        let space = if handle == 0 {
            if device.va_mode == 2 {
                return status::INVALID_STATE;
            }
            if !device.va_plain {
                return status::NOT_SUPPORTED;
            }
            VaSpace::DEVICE_DEFAULT
        } else {
            match self.classes.find(device.client, handle) {
                None => return status::OBJECT_NOT_FOUND,
                Some(entry) if entry.kind != Kind::VaSpace => return status::INVALID_OBJECT_HANDLE,
                Some(_) => match self.classes.space(device.client, handle) {
                    Some(space) => space,
                    None => return status::INVALID_STATE,
                },
            }
        };
        vaspace::va_caps(&space, params)
    }

    /// The device above the parent of a new object, with the GPU id.
    fn device_above(&self, object: &ObjectRef) -> Option<Entry> {
        self.classes
            .find(object.client, object.parent)
            .and_then(|parent| self.classes.device_of(&parent))
    }

    /// Enters a constructed memory object into both tables.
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
    ) -> NvStatus {
        let Some(device) = self.device_above(object) else {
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
                },
                p2p: 0,
                duped: false,
            },
        )
    }

    /// 0x40 (`memory::video`): frames of the GPU's physical memory allocator.
    fn video_memory(&mut self, object: &ObjectRef, params: &mut [u8]) -> NvStatus {
        let Some(device) = self.device_above(object) else {
            return status::INVALID_OBJECT_PARENT;
        };
        let region = match self.gpus.facts_mut(device.gpu_id) {
            Some(facts) if facts.boot0 != 0 => facts.video,
            _ => None,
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
        let granted = match self
            .classes
            .memory
            .video_alloc(device.gpu_id, &mut reply, &region)
        {
            Ok(granted) => granted,
            Err(status) => return status,
        };
        let scrub_status = self.engine.scrub_video_memory(
            device.gpu_id,
            granted.offset,
            granted.size,
            &self.classes.channels,
        );
        if scrub_status != status::OK {
            return scrub_status;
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
                    pte_kind: granted.pte_kind,
                },
                p2p: 0,
                duped: false,
            },
        );
        if rc == status::OK {
            copy_block(&mut params[..memory::PARAMS], &reply);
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
        let mut reply = [0u8; memory::PARAMS];
        copy_block(&mut reply, &params[..memory::PARAMS]);
        let request = match memory::system(&mut reply) {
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
            self.os.free_pages(
                device.gpu_id,
                pages,
                count,
                request.contiguous,
                request.cache,
            );
            return refused;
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
        self.memory_entry(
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
                },
                p2p: 0,
                duped: false,
            },
        )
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
            VaSpace::DEVICE_DEFAULT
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
        let heap = memory::Heap {
            start: space.start,
            limit: space.limit,
            externally_owned: space.externally_owned,
        };
        let reserves = memory::virtual_reserves(params);
        let mut reply = [0u8; memory::PARAMS];
        copy_block(&mut reply, &params[..memory::PARAMS]);
        let range =
            match self
                .classes
                .memory
                .virtual_alloc(object.client, handle, &mut reply, &heap)
            {
                Ok(range) => range,
                Err(status) => return status,
            };
        if let (true, Some(range)) = (reserves, range) {
            let size = range.last - range.base + 1;
            if self.os.reserve_page_tables(device.gpu_id, range.base, size) != status::OK {
                // The original does not give the range back to the address heap: it is
                // lost until the address space goes.
                let _ = self.classes.memory.insert(memory::Object {
                    client: object.client,
                    handle: 0,
                    gpu: device.gpu_id,
                    size,
                    backing: Backing::Virtual {
                        space: handle,
                        range: Some(range),
                    },
                    p2p: 0,
                    duped: false,
                });
                return status::INSUFFICIENT_RESOURCES;
            }
        }
        copy_block(&mut params[..memory::PARAMS], &reply);
        self.memory_entry(
            object,
            memory::Object {
                client: object.client,
                handle: object.handle,
                gpu: device.gpu_id,
                size: quad(params, 64),
                backing: Backing::Virtual {
                    space: handle,
                    range,
                },
                p2p: 0,
                duped: false,
            },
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
                Some(Backing::Virtual { .. }) => return status::INVALID_ARGUMENT,
                None => return status::INVALID_STATE,
            },
            // An object without a GPU behind it.
            Kind::ConfidentialCompute => return status::INVALID_OBJECT,
            // Pre-Volta channels with RM-owned USERD are mapped by libcuda through the
            // channel handle. [O] Stock 580 on a GM107 answers 2 (FBMEM).
            Kind::Channel => match self.classes.channels.channel_userd(client, handle) {
                Some(_) => memory::ADDR_SPACE_FBMEM,
                None => return status::NOT_SUPPORTED,
            },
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
        let parent_is_group = self
            .classes
            .find(object.client, object.parent)
            .is_some_and(|parent| parent.kind == Kind::ChannelGroup);
        let classes = &mut *self.classes;
        let view = View {
            entries: &classes.entries,
            spaces: &classes.spaces,
            memory: &classes.memory,
            device: Some(device),
        };
        let owner = (scope.isolation_of)(object.client).unwrap_or(scope.caller.owner);
        let result = classes.channels.channel_alloc(
            &mut *self.engine,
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
                owner,
                params,
                internal: scope.internal,
            },
        );
        if result != status::OK {
            return result;
        }
        let result = self.child(object, Kind::Channel);
        if result != status::OK {
            self.classes
                .channels
                .channel_free(&mut *self.engine, object.client, object.handle);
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
                device: Some(device),
            };
            classes
                .channels
                .object_free(&mut *self.engine, &view, object.client, object.handle);
        }
        result
    }

    /// 0x79 (and 0x05 after the fixup) under any object (`event::Table::construct`).
    fn event(&mut self, object: &ObjectRef, class: u32, params: &mut [u8]) -> NvStatus {
        let classes = &mut *self.classes;
        let entries = &classes.entries;
        let client = object.client;
        // Objects that implement INotifier.
        let source = |handle: u32| {
            let entry = entries
                .iter()
                .flatten()
                .find(|entry| entry.client == client && entry.handle == handle)?;
            match entry.kind {
                Kind::Subdevice => Some(event::Source::Subdevice),
                Kind::Channel | Kind::EngineObject => Some(event::Source::Notifier),
                _ => None,
            }
        };
        let result = classes.events.construct(
            &mut event::Request {
                client,
                handle: object.handle,
                class,
                params,
            },
            &source,
        );
        if result != status::OK {
            return result;
        }
        let result = self.child(object, Kind::Event);
        if result != status::OK {
            self.classes.events.destruct(client, object.handle);
        }
        result
    }

    /// Controls of the channel classes and the two device and subdevice commands that
    /// read channel state.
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
            device,
        };
        let (client, handle) = (object.client, object.handle);
        let channels = &mut classes.channels;
        match (entry.kind, cmd) {
            (Kind::ChannelGroup, channel::CMD_SCHEDULE) => {
                channels.schedule(&mut *self.engine, &view, client, handle, params)
            }
            (Kind::ChannelGroup, channel::CMD_SET_TIMESLICE) => {
                channels.set_timeslice(&mut *self.engine, client, handle, params)
            }
            (Kind::ChannelGroup, channel::CMD_PREEMPT) => {
                channels.preempt(&mut *self.engine, client, handle, params)
            }
            (Kind::Channel, channel::CMD_CLASS_ENGINE_ID) => {
                channels.class_engine_id(client, handle, params)
            }
            (Kind::Channel, channel::CMD_CHANNEL_SCHEDULE) => {
                channels.channel_schedule(&mut *self.engine, &view, client, handle, params)
            }
            (Kind::Channel, channel::CMD_CHANNEL_BIND) => {
                channels.channel_bind(&mut *self.engine, client, handle, params)
            }
            (Kind::Channel, channel::CMD_WORK_SUBMIT_TOKEN) => {
                channels.work_submit_token(&mut *self.engine, &mut *self.os, client, handle, params)
            }
            (Kind::Channel, channel::CMD_SET_WORK_SUBMIT_TOKEN_NOTIF) => {
                channels.set_work_submit_token_notif(client, handle, params)
            }
            (Kind::Device, channel::CMD_CHANNEL_LIST) => {
                channels.channel_list(client, params, self.nested)
            }
            (Kind::Subdevice, channel::CMD_CTX_BUFFER_SIZE) => {
                channels.context_buffer_size(&mut *self.engine, &view, client, params)
            }
            (Kind::Subdevice, channel::CMD_PROMOTE_CTX) => {
                channels.promote_ctx(&mut *self.engine, client, params)
            }
            (Kind::Subdevice, channel::CMD_EVICT_CTX) => {
                channels.evict_ctx(&mut *self.engine, client, params)
            }
            _ => status::NOT_SUPPORTED,
        }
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
            instance: 0,
            cache_instance: None,
            watchdog: Requests::default(),
            va_mode: 0,
            va_plain: false,
        })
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
        // On a Turing–Blackwell GPU run by GSP-RM these live in GSP-RM (the kernel's gsp_route.rs makes them there,
        // or fails the allocation); nvdriver keeps a plain child for the handle: channel groups, context shares,
        // channels, compute/3D and copy objects, and events below them.
        if matches!(
            object.class,
            0xa06c
                | 0x9067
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
                | 0xc597
                | 0xc697
                | 0xc797
                | 0xc997
                | 0xcb97
                | 0xcd97
                | 0xc5b5
                | 0xc6b5
                | 0xc7b5
                | 0xc8b5
                | 0xc9b5
                | 0xcab5
        ) || (object.class == 0x79
            && self
                .classes
                .find(object.client, object.parent)
                .is_some_and(|p| matches!(p.kind, Kind::BinaryApi)))
        {
            if let Some(d) = self.classes.ancestor_device(object.client, object.parent) {
                if self.gpus.facts_mut(d.gpu_id).is_some_and(|f| f.is_gsp_rm()) {
                    return self.child(object, Kind::BinaryApi);
                }
            }
        }
        match object.class {
            CLASS_DEVICE => self.device(object, params, scope),
            CLASS_SUBDEVICE => self.subdevice(object, params),
            0x2 => {
                let st = self.child(object, Kind::ContextDma);
                if st == status::OK && params.len() >= 12 {
                    if let Some(entry) = self.classes.find_mut(object.client, object.handle) {
                        entry.instance = get(params, 8);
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
            | CLASS_SEMAPHORE_SURFACE
            | 0x70
            | 0x90e0
            | 0x90e1
            | 0x90e7
            | 0x90e8
            | 0x90ec
            | 0xc3e0
            | 0xc3e1
            | channel::CLASS_FAULT_BUFFER_MAXWELL => self.child(object, Kind::BinaryApi),
            CLASS_CONFIDENTIAL_COMPUTE => self.child(object, Kind::ConfidentialCompute),
            vaspace::CLASS_VASPACE => self.va_space(object, params),
            CLASS_P2P => self.p2p_object(object, params),
            vaspace::CLASS_THIRD_PARTY_P2P => self.third_party_p2p(object, params),
            memory::CLASS_VIDEO => self.video_memory(object, params),
            memory::CLASS_SYSTEM => self.system_memory(object, params),
            memory::CLASS_VIRTUAL => self.virtual_memory(object, params),
            memory::CLASS_OS_DESCRIPTOR => self.os_descriptor_memory(object, params, scope),
            memory::CLASS_USERMODE => self.register_window(object, 0x81_0000, 0x1_0000, true),
            // Turing / Ampere usermode window (`NV_VIRTUAL_FUNCTION + 0x30000`).
            0xc461 | 0xc561 => self.register_window(object, 0xbb_0000, 0x1_0000, true),
            // `RM_USER_SHARED_DATA` (`0xde`): 16 KiB shared-data sysmem buffer.
            0xde => {
                let mut synth = [0u8; memory::PARAMS];
                put(&mut synth, 0, 0x4e56_5253);
                put(&mut synth, 24, 0x2a00_0000);
                put(&mut synth, 64, 0x4000);
                self.system_memory(object, &mut synth)
            }
            memory::CLASS_SUBDEVICE_MASTER => self.register_window(object, 0, 0x1000, false),
            channel::CLASS_GROUP => self.channel_group(object, params, scope),
            channel::CLASS_SHARE => self.context_share(object, params),
            channel::CLASS_CHANNEL
            | channel::CLASS_CHANNEL_KEPLER_B
            | channel::CLASS_CHANNEL_MAXWELL
            | channel::CLASS_CHANNEL_PASCAL => self.gpfifo_channel(object, params, scope),
            channel::CLASS_COMPUTE
            | channel::CLASS_COMPUTE_MAXWELL_A
            | channel::CLASS_COMPUTE_MAXWELL_B
            | channel::CLASS_COMPUTE_PASCAL_A
            | channel::CLASS_COMPUTE_PASCAL_B
            | channel::CLASS_COPY
            | channel::CLASS_COPY_MAXWELL
            | channel::CLASS_COPY_PASCAL_A
            | channel::CLASS_COPY_PASCAL_B
            | channel::CLASS_NVDEC
            | channel::CLASS_NVENC => self.engine_object(object, params),
            event::CLASS_OS_EVENT
            | event::CLASS_KERNEL_CALLBACK
            | event::CLASS_KERNEL_CALLBACK_EX => self.event(object, object.class, params),
            // No other class has a constructor yet.
            _ => status::NOT_SUPPORTED,
        }
    }

    fn destruct(&mut self, object: &ObjectRef) {
        #[cfg(test)]
        self.classes.destroyed.push(object.handle);
        match self
            .classes
            .find(object.client, object.handle)
            .map(|entry| entry.kind)
        {
            Some(Kind::Event) => self.classes.events.destruct(object.client, object.handle),
            Some(Kind::EngineObject) => {
                let classes = &mut *self.classes;
                let view = View {
                    entries: &classes.entries,
                    spaces: &classes.spaces,
                    memory: &classes.memory,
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
                self.classes
                    .channels
                    .channel_free(&mut *self.engine, object.client, object.handle);
                // The channel held a reference on the descriptor of its USERD memory: an
                // object that was freed meanwhile gives its frames back with the last
                // such channel.
                if let Some(channel) = channel.filter(|channel| channel.userd_memory == 0) {
                    if !self
                        .classes
                        .channels
                        .userd_orphan(channel.gpu, channel.userd_base)
                    {
                        self.classes
                            .memory
                            .drop_video_orphan(channel.gpu, channel.userd_base);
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
                    self.classes.channels.internal_free(
                        &mut *self.engine,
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
        self.classes
            .channels
            .userd_released(object.client, object.handle);
        if let Some(memory) = self.classes.memory.remove(object.client, object.handle) {
            // The object's CPU mappings end with it, in the order they were made.
            let os = &mut *self.os;
            self.classes
                .memory
                .drop_mappings(object.client, object.handle, |mapping| {
                    match memory.backing {
                        Backing::System { pages, .. } => os.user_unmap(pages, mapping.address),
                        Backing::Video { .. } => os.unmap_video(memory.gpu, mapping.address),
                        Backing::Register { .. } => os.unmap_register(memory.gpu, mapping.address),
                        _ => {}
                    }
                });
            if !self
                .classes
                .memory
                .has_backing_ref(memory.gpu, memory.backing)
            {
                memory::release(&memory, self.os);
            }
        }
        let Some(entry) = self.classes.remove(object.client, object.handle) else {
            return;
        };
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
        // Physical channel (0xc572) depends on its channel (0xc36f).
        if candidate.class == channel::CLASS_PHYSICAL_CHANNEL
            && channels
                .channel(client, object.handle)
                .is_some_and(|ch| ch.physical == candidate.handle)
        {
            return true;
        }
        // Engine objects (0xc3b5, etc.) on a channel depend on its physical channel (0xc572).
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
        self.classes.p2p.iter().flatten().any(|entry| {
            entry.client == client
                && entry.handle == candidate.handle
                && entry.state.depends_on(object.handle)
        })
    }

    fn nested_free(&self, object: &ObjectRef) -> Option<u32> {
        let channels = &self.classes.channels;
        if object.class == channel::CLASS_GROUP_CONTEXT {
            return channels
                .groups
                .iter()
                .flatten()
                .find(|g| g.client == object.client && g.context == object.handle)
                .map(|g| g.graphics_context)
                .filter(|h| *h != 0);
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
        let Some(gpu) = self.gpus.facts_mut(entry.gpu_id) else {
            // The GPU left the driver while the object was alive.
            return status::INVALID_STATE;
        };
        if gpu.boot0 == 0 {
            return status::NOT_SUPPORTED;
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
            CMD_PCI_BAR_INFO => match &gpu.bars {
                Some(bars) => pci_bar_info(bars, params),
                None => status::NOT_SUPPORTED,
            },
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
                gpu_info_v2_with_pdi(pdi, params)
            }
            CMD_BUS_INFO => bus_info_v1(entry.gpu_id, params, self.nested),
            CMD_BUS_INFO_V2 => bus_info_v2(entry.gpu_id, params),
            CMD_BIOS_INFO => crate::rmapi::nvml_ctrl::bios_info_v1_with_version(
                gpu.bios_version,
                gpu.bios_oem_version,
                params,
                self.nested,
            ),
            CMD_GPU_QUERY_ECC_CONFIGURATION => {
                crate::rmapi::nvml_ctrl::gpu_query_ecc_configuration(gpu.ecc_enabled, params)
            }
            CMD_GPU_GET_OEM_BOARD_INFO => {
                let st = crate::rmapi::nvml_ctrl::gpu_oem_board_info(params);
                if st == status::OK && gpu.props.inforom_valid {
                    if gpu.props.inforom_build_date != 0 {
                        put(params, 0x00, gpu.props.inforom_build_date);
                    }
                    if gpu.props.inforom_serial[0] != 0 {
                        let mut i = 0usize;
                        while i < 16 {
                            params[0x1c + i] = gpu.props.inforom_serial[i];
                            i += 1;
                        }
                    }
                    if gpu.props.inforom_part[0] != 0 {
                        let mut i = 0usize;
                        while i < 20 {
                            params[0x44 + i] = gpu.props.inforom_part[i];
                            i += 1;
                        }
                    }
                }
                st
            }
            CMD_GPU_GET_INFOROM_OBJECT_VERSION => {
                crate::rmapi::nvml_ctrl::gpu_inforom_object_version(params)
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
            CMD_GPU_GET_ENGINES_V2 | CMD_GPU_GET_FABRIC_PROBE_STATE => {
                clear(params);
                status::OK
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
            CMD_CLK_DOMAINS_GET_INFO => crate::rmapi::nvml_ctrl::clk_domains_info(params),
            CMD_PERF_GET_PERF_DECREASE_INFO_A014 => {
                crate::rmapi::nvml_ctrl::perf_get_perf_decrease_info_a014(params)
            }
            CMD_PERF_GET_PSTATES20_BOOST => crate::rmapi::nvml_ctrl::perf_pstates20_boost(params),
            CMD_PERF_GET_CLOCKS_THROTTLE_REASONS_COUNTERS => {
                crate::rmapi::nvml_ctrl::perf_clocks_throttle_reasons_counters(params)
            }
            CMD_PERF_VPSTATES_GET_INFO => crate::rmapi::nvml_ctrl::perf_vpstates_info(params),
            CMD_PERF_VPSTATES_GET_CONTROL => crate::rmapi::nvml_ctrl::perf_vpstates_control(params),
            CMD_PERF_PSTATES_GET_INFO => crate::rmapi::nvml_ctrl::perf_pstates_info(params),
            CMD_PERF_PSTATES_GET_STATUS => crate::rmapi::nvml_ctrl::perf_pstates_status(params),
            CMD_PMGR_PWR_MONITOR_GET_INFO => crate::rmapi::nvml_ctrl::pmgr_pwr_monitor_info(params),
            CMD_PMGR_PWR_MONITOR_GET_STATUS => {
                crate::rmapi::nvml_ctrl::pmgr_pwr_monitor_status_with_mw(gpu.live_power_mw, params)
            }
            CMD_PMGR_PWR_POLICY_GET_INFO => crate::rmapi::nvml_ctrl::pmgr_pwr_policy_info(params),
            CMD_PMGR_PWR_POLICY_GET_CONTROL => {
                crate::rmapi::nvml_ctrl::pmgr_pwr_policy_control_mw(gpu.power_limit_mw, params)
            }
            CMD_PMGR_PWR_POLICY_IDX_LIMIT_ARB_INPUT_GET_CLIENT => {
                crate::rmapi::nvml_ctrl::pmgr_pwr_policy_limit_arb_input_get_mw(
                    gpu.power_limit_mw,
                    params,
                )
            }
            CMD_PMGR_PWR_POLICY_IDX_LIMIT_ARB_INPUT_GET => {
                crate::rmapi::nvml_ctrl::pmgr_pwr_policy_limit_get_mw(gpu.power_limit_mw, params)
            }
            CMD_PMGR_PWR_POLICY_IDX_LIMIT_ARB_INPUT_SET => {
                crate::rmapi::nvml_ctrl::pmgr_pwr_policy_limit_arb_input_set(
                    &mut gpu.power_limit_mw,
                    params,
                )
            }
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
            CMD_FB_INFO_V2 if gpu.is_gm10x() => match (&gpu.bars, gpu.video) {
                (Some(bars), Some(v)) if v.base <= v.last => {
                    let region = Extent {
                        base: v.base,
                        last: v.last,
                    };
                    match self.classes.memory.video_heap_stats(entry.gpu_id, region) {
                        Ok((used, largest_free)) => {
                            let kib = |b: u64| (b >> 10).min(u64::from(u32::MAX)) as u32;
                            let size = v.last - v.base + 1;
                            let heap = Gm10xHeapKib {
                                size: kib(size),
                                free: kib(size.saturating_sub(used)),
                                largest_free: kib(largest_free),
                            };
                            let ram = if gpu.vram_bytes != 0 {
                                gpu.vram_bytes
                            } else {
                                v.last + 1
                            };
                            fb_info_v2_gm10x(bars, kib(ram), heap, params)
                        }
                        Err(st) => st,
                    }
                }
                _ => status::NOT_SUPPORTED,
            },
            CMD_FB_INFO_V2 => match &gpu.bars {
                Some(bars) => {
                    let usable_vram = gpu
                        .video
                        .map_or(0, |v| v.last.saturating_add(1).saturating_add(0x2000_0000));
                    match self.classes.memory.video_allocated_bytes(entry.gpu_id) {
                        Ok(used) => {
                            let st = fb_info_v2_with_usable(bars, usable_vram, used, params);
                            match gpu.video {
                                Some(v) if st == status::OK && v.base <= v.last => {
                                    let region = Extent {
                                        base: v.base,
                                        last: v.last,
                                    };
                                    match self.classes.memory.video_heap_stats(entry.gpu_id, region)
                                    {
                                        Ok((in_region, _)) => {
                                            fb_info_v2_client_heap(region, in_region, params);
                                            status::OK
                                        }
                                        Err(st) => st,
                                    }
                                }
                                _ => st,
                            }
                        }
                        Err(st) => st,
                    }
                }
                None => status::NOT_SUPPORTED,
            },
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
            // [O] GM107 has no ECC; stock answers NOT_SUPPORTED.
            CMD_GPU_ECC_STATUS if gpu.arch()[0] == 0x110 => status::NOT_SUPPORTED,
            CMD_GPU_ECC_STATUS => {
                clear(params);
                if gpu.ecc_enabled && params.len() >= 0xf4 {
                    // NV2080_CTRL_GPU_QUERY_ECC_UNIT_STATUS: enabled(1), scrubComplete(1), supported(1)
                    // for units 0 (FBPA), 1 (L2), 3 (L1), 4 (RF), 5 (CBU), 6 (TEX), matching 580.178.04.
                    for &off in &[0x00usize, 0x28, 0x78, 0xa0, 0xc8, 0xf0] {
                        put(params, off, 0x0001_0101);
                    }
                }
                status::OK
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
                crate::gpu::nvlink::encode_status_gv100_with_pci(
                    entry.gpu_id,
                    local_pci,
                    &links,
                    &remote_pcis,
                    params,
                )
            }
            // 0x20809001 `_nv057541rm` [A][O]: NV2080_CTRL_CMD_CLK_GET_DOMAINS (8 bytes).
            CMD_CLK_GET_DOMAINS => {
                if params.len() < 8 {
                    return NvStatus(0x3a);
                }
                let dom_type = get(params, 4);
                let mask = match dom_type {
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
                    let (flags, freq, src, res) = match dom {
                        0x0000_0001 => (0x0, gpu.live_gpc_khz, 0x00, 0x0000_0000), // GPCCLK
                        0x0000_0002 => (0x0, gpu.live_xbar_khz, 0x00, 0x0000_0000), // XBARCLK
                        0x0000_0004 => (0x0, gpu.live_sys_khz, 0x00, 0x0000_0000), // SYSCLK
                        0x0000_0010 => (0x5, gpu.live_mclk_khz, 0x0b, gpu.live_mclk_khz), // MCLK
                        0x0000_0020 => (0x0, 0x0008_b678, 0x15, 0x0000_0000), // HOSTCLK 571 MHz
                        0x0004_0000 => (0x8, 0x0001_a5e0, 0x11, 0x0001_a5e0), // UTILSCLK 108 MHz
                        0x0008_0000 => (0x8, 0x0008_3d60, 0x07, 0x0008_3d60), // PWRCLK 540 MHz
                        0x0010_0000 => (0x0, gpu.live_nvd_khz, 0x00, 0x0000_0000), // NVDCLK
                        0x0020_0000 => (0x0, 0x0000_0003, 0x00, 0x0000_0003), // PCIEGENCLK Gen3
                        _ => (0, 0, 0, 0),
                    };
                    put(params, base, flags);
                    put(params, base + 0x08, freq);
                    put(params, base + 0x0c, freq);
                    put(params, base + 0x10, src);
                    put(params, base + 0x14, res);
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
                    let (clk_dom, flags, pct) = match pub_dom {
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
                    0x0001_0000 => 1, // CUDA_MAX (boost 1530 MHz)
                    0x0000_0800 => 2, // FULL_DEFLECTION / BASE (1290 MHz)
                    0x0000_0400 => 3, // INFLECTION0 / BOOST (1530 MHz)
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
                let gpc_khz = match idx {
                    1 | 3 => 1_530_000, // boost 1530 MHz
                    _ => 1_290_000,     // base 1290 MHz
                };
                for i in 0..count {
                    let base = 20 + i * 16;
                    let dom = get(params, base);
                    let freq = match dom {
                        0x0000_0001 => gpc_khz, // GPCCLK
                        0x0000_0010 => 877_000, // MCLK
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
            // 0x20802068 `_nv058388rm` [A][O]: NV2080_CTRL_CMD_PERF_GET_CURRENT_PSTATE (4 bytes; 1 = P0).
            CMD_PERF_GET_CURRENT_PSTATE => {
                if params.len() < 4 {
                    return NvStatus(0x3a);
                }
                put(params, 0, 0x1);
                status::OK
            }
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
            CMD_CE_ALL_CAPS => match gpu.ce {
                CeState::Loaded(mapping) => {
                    ce_all_caps_for_arch(gpu.arch(), gpu.active_nvlink_mask, &mapping, params)
                }
                CeState::Unknown => match CeMapping::default_for_arch(gpu.arch()) {
                    Some(mapping) => {
                        ce_all_caps_for_arch(gpu.arch(), gpu.active_nvlink_mask, &mapping, params)
                    }
                    None => status::NOT_SUPPORTED,
                },
                CeState::NotLoaded => status::NOT_SUPPORTED,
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
                for i in 0..num_domains {
                    let dom = get(params, 4 + 16 * i);
                    let pct = match dom {
                        0x1 => gpu.live_gpu_util_pct.min(100),
                        0x10 => gpu.live_mem_util_pct.min(100),
                        0x20 | 0x1000 | 0x10_0000 => 0,
                        _ => return status::INVALID_ARGUMENT,
                    };
                    put(params, 8 + 16 * i, pct);
                }
                put(params, 0x488, 166_667); // samplingPeriodUs
                put(params, 0x48c, 1); // bValid
                status::OK
            }
            // 0x20800513 `_nv058657rm` [A]: NV2080_CTRL_CMD_THERMAL_SYSTEM_EXECUTE_V2 (1432 bytes).
            CMD_THERMAL_SYSTEM_EXECUTE_V2 => {
                crate::rmapi::nvml_ctrl::thermal_system_execute_v2(gpu.temp_celsius, params)
            }
            CMD_GR_INFO => match &gpu.gr_fs {
                Some(fs) => gr_info_for_arch(gpu.arch(), fs, params, self.nested),
                None => status::NOT_SUPPORTED,
            },
            // [O] Stock GM107 GR caps (48 bytes, Tesla M10).
            CMD_GR_CAPS_V2 if gpu.arch()[0] == 0x110 && gpu.gr_fs.is_some() => {
                clear(params);
                const GM107: [u32; 12] = [
                    0x0000_2eb0,
                    0x0100_0000,
                    0x1000_0000,
                    0x1000_0800,
                    0x0080_0010,
                    0x0000_801c,
                    0,
                    0,
                    0,
                    0,
                    1,
                    0,
                ];
                for (i, &w) in GM107.iter().enumerate() {
                    if 4 * i + 4 <= params.len() {
                        put(params, 4 * i, w);
                    }
                }
                status::OK
            }
            CMD_GR_CAPS_V2 => match &gpu.gr_fs {
                Some(_) => gr_caps_v2(params),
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
            CMD_GPU_SHORT_NAME_STRING => gpu_short_name_string(gpu.boot0, params),
            // 0x801307 `_nv022176rm` [A] -> `_nv043913rm` [D]: GV100 FB caps bytes.
            CMD_FB_CAPS_V2 => {
                params[0] = 0x0b;
                params[1] = 0x01;
                params[2] = if gpu.props.is_virtual { 0x02 } else { 0x12 };
                status::OK
            }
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
                    let gpc_id = get(params, 0);
                    if gpc_id < fs.gpc_mask.count_ones() && (gpc_id as usize) < fs.tpc_masks.len() {
                        put(params, 4, fs.tpc_masks[gpc_id as usize]);
                        status::OK
                    } else {
                        status::INVALID_ARGUMENT
                    }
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
            CMD_GR_TPC_MASK => match &gpu.gr_fs {
                Some(fs) => {
                    let gpc_id = get(params, 0x10);
                    if gpc_id < fs.gpc_mask.count_ones() && (gpc_id as usize) < fs.tpc_masks.len() {
                        put(params, 0x14, fs.tpc_masks[gpc_id as usize]);
                        status::OK
                    } else {
                        status::INVALID_ARGUMENT
                    }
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
            0x80_1713 => {
                if params.len() < 2 {
                    return status::INVALID_PARAM_STRUCT;
                }
                params[0] = 0x06;
                params[1] = 0x20;
                status::OK
            }
            0x80_1109 => {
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
            // [O] Stock GM107 engine list: GR0, CE0, CE2, NVDEC, NVENC, 0x22, SEC.
            CMD_ENGINES if gpu.arch()[0] == 0x110 => {
                clear(params);
                const GM107: [u32; 8] = [7, 0x01, 0x09, 0x0b, 0x13, 0x1b, 0x22, 0x26];
                for (i, &w) in GM107.iter().enumerate() {
                    if 4 * i + 4 <= params.len() {
                        put(params, 4 * i, w);
                    }
                }
                status::OK
            }
            CMD_ENGINES => {
                let stage = gpu.engine_stage();
                // The handler takes the GPU's device lock itself (`_nv054100rm`), which
                // fails for a GPU that gpumgrGetGpu no longer returns.
                if self.gpus.instance_of(entry.gpu_id).is_none() {
                    return status::INVALID_DEVICE;
                }
                match stage {
                    Some(stage) => kernel_ce::engines(stage, params),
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
            // `_nv057774rm` (`0x20808163`, 4 bytes): resource lock acquire (`0=>8, 1=>2, 2=>1`, else 0x69).
            CMD_GPU_ACQUIRE_RESOURCE_LOCK => {
                if params.len() < 4 {
                    return NvStatus(0x3a);
                }
                let kind = get(params, 0) as usize;
                if kind > 2 {
                    return status::INVALID_ARGUMENT;
                }
                let limit = match kind {
                    0 => 8,
                    1 => 2,
                    _ => 1,
                };
                if gpu.props.resource_locks[kind] >= limit {
                    return NvStatus(0x69);
                }
                gpu.props.resource_locks[kind] += 1;
                status::OK
            }
            // `_nv057887rm` (`0x20808164`, 4 bytes): resource lock release (`kind <= 2`, else 0x1f).
            CMD_GPU_RELEASE_RESOURCE_LOCK => {
                if params.len() < 4 {
                    return NvStatus(0x3a);
                }
                let kind = get(params, 0) as usize;
                if kind > 2 {
                    return status::INVALID_ARGUMENT;
                }
                gpu.props.resource_locks[kind] = gpu.props.resource_locks[kind].saturating_sub(1);
                status::OK
            }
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
            // `_nv058539rm` (`0x2080a02f`, 1 byte): `params[0] = *(perf+0x353)` (0 on GV100).
            CMD_PERF_GET_BYTE_353 => {
                if params.is_empty() {
                    return NvStatus(0x3a);
                }
                params[0] = 0;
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
                let operation = match method.id {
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
            _ => ctrl_ext::dispatch(method.id, params)
                .or_else(|| ctrl_ext2::dispatch(method.id, params))
                .or_else(|| ctrl_ext3::dispatch(method.id, params))
                .or_else(|| ctrl_ext4::dispatch(method.id, params))
                .or_else(|| ctrl_ext5::dispatch(method.id, params))
                .or_else(|| ctrl_ext6::dispatch(method.id, params))
                .or_else(|| ctrl_ext7::dispatch(method.id, params))
                .or_else(|| ctrl_ext8::dispatch(method.id, params))
                .or_else(|| ctrl_ext9::dispatch(method.id, params))
                .or_else(|| ctrl_ext10::dispatch(method.id, params))
                .unwrap_or(status::NOT_SUPPORTED),
        }
    }
}
