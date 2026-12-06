//! Controls of the client object (NV01_ROOT, class RmClientResource) that the test
//! workload issues before it allocates its first device.
//!
//! | command | original handler | body |
//! |---|---|---|
//! | 0x101 (deprecated) | converter found by `_nv000745rm`, runs 0x13e | [`build_version`] |
//! | 0x13e | `_nv019691rm` | [`build_version_v2`] |
//! | 0x1f0 | `_nv019699rm` | [`features`] |
//! | 0x201 | `_nv019623rm` -> `_nv031389rm` | [`attached_ids`] |
//! | 0x202 | `_nv019626rm` -> `_nv031409rm` | [`id_info`] |
//! | 0x205 | `_nv019625rm` -> `_nv031410rm` | [`id_info_v2`] |
//! | 0x214 | `_nv019633rm` -> `_nv031430rm` | [`probed_ids`] |
//! | 0x215 | `_nv019618rm` | [`attach_ids`] |
//! | 0x288 | `_nv019622rm` -> `_nv031370rm` | [`active_device_ids`] |
//! | 0xa04 | `_nv019686rm` -> `_nv031322rm` | [`boost_group_info`] |
//! | 0xd04 | `_nv019597rm` -> `_nv019599rm` | [`ShareList::set_inherited`] |
//! | 0x136 | `_nv019698rm` | [`fabric_status`] |
//! | 0x216 | `_nv019619rm` -> `_nv031389rm` | [`detach_ids`] |
//! | 0x27b | `_nv019630rm` | [`memop_enable`] |
//!
//! The handlers read the GPU manager's probed table, its attached-GPU table and a few
//! fields of each attached GPU object; [`SystemView`] supplies exactly those inputs.
use crate::rmapi::status;
use nv_rs_abi::NvStatus;

pub const MAX_GPUS: usize = 32;
pub const INVALID_ID: u32 = 0xffff_ffff;
/// `NV0000_CTRL_GPU_ATTACH_ALL_PROBED_IDS`.
pub const ATTACH_ALL_PROBED: u32 = 0xffff;
/// Default `force_p2p` override bitmask (`0x11` = PCIe BAR1 P2P Read + Write unlocked).
pub const FORCE_P2P_DEFAULT: u32 = 0x11;
/// Opt-in bit in `force_p2p` (`0x211`) to advertise PCIe P2P Atomics (`NV0000_CTRL_SYSTEM_GET_P2P_CAPS_ATOMICS_SUPPORTED`).
pub const FORCE_P2P_ATOMICS_BIT: u32 = 0x200;
/// Opt-in bit in `force_p2p` (`0x1011`): report PCIe P2P on GM10x (Tesla M10) dies, which stock and
/// the default report as GPU_NOT_SUPPORTED. Only for dies whose switch ports route peer traffic
/// directly (ACS P2P redirect off) on a host with an identity IOMMU domain.
pub const FORCE_P2P_GM10X_BIT: u32 = 0x1000;
/// `NV0000_CTRL_SYSTEM_GET_P2P_CAPS_ATOMICS_SUPPORTED` (bit 4).
pub const P2P_CAPS_ATOMICS_SUPPORTED: u32 = 1 << 4;

pub const CMD_BUILD_VERSION: u32 = 0x101;
pub const CMD_P2P_GET_CAPS_V2: u32 = 0x127;
pub const CMD_P2P_GET_CAPS_V2_EXT: u32 = 0x12b;
pub const CMD_BUILD_VERSION_V2: u32 = 0x13e;
pub const CMD_FABRIC_STATUS: u32 = 0x136;
pub const CMD_P2P_CAPS_MATRIX: u32 = 0x13a;
pub const CMD_FEATURES: u32 = 0x1f0;
pub const CMD_ATTACHED_IDS: u32 = 0x201;
pub const CMD_ID_INFO: u32 = 0x202;
pub const CMD_ID_INFO_V2: u32 = 0x205;
pub const CMD_PROBED_IDS: u32 = 0x214;
pub const CMD_ATTACH_IDS: u32 = 0x215;
pub const CMD_DETACH_IDS: u32 = 0x216;
pub const CMD_GET_PCI_INFO: u32 = 0x21b;
pub const CMD_QUERY_DRAIN_STATE: u32 = 0x279;
pub const CMD_MEMOP_ENABLE: u32 = 0x27b;
pub const CMD_ACTIVE_DEVICE_IDS: u32 = 0x288;
pub const CMD_WAIT_ATTACH_NODES: u32 = 0x289;
pub const CMD_BOOST_GROUP_INFO: u32 = 0xa04;
pub const CMD_GET_ACCOUNTING_STATE: u32 = 0xb02;
pub const CMD_SET_INHERITED_SHARE_POLICY: u32 = 0xd04;

/// Client-object commands with a body in this module.
pub const IMPLEMENTED: [u32; 20] = [
    CMD_FABRIC_STATUS,
    CMD_P2P_GET_CAPS_V2,
    CMD_P2P_CAPS_MATRIX,
    CMD_DETACH_IDS,
    CMD_GET_PCI_INFO,
    CMD_QUERY_DRAIN_STATE,
    CMD_MEMOP_ENABLE,
    CMD_BUILD_VERSION,
    CMD_BUILD_VERSION_V2,
    CMD_FEATURES,
    CMD_ATTACHED_IDS,
    CMD_ID_INFO,
    CMD_ID_INFO_V2,
    CMD_PROBED_IDS,
    CMD_ATTACH_IDS,
    CMD_ACTIVE_DEVICE_IDS,
    CMD_WAIT_ATTACH_NODES,
    CMD_BOOST_GROUP_INFO,
    CMD_GET_ACCOUNTING_STATE,
    CMD_SET_INHERITED_SHARE_POLICY,
];

use core::sync::atomic::{AtomicU8, AtomicUsize, Ordering};

/// Strings the original returns for 0x13e and 0x101 (read from its replies under emulation).
/// A driver that presents the 580.178.04 interface has to report this identity: the
/// userspace libraries compare the driver version string with their own.
pub const DRIVER_VERSION: &[u8] = b"580.178.04";
pub const VERSION: &[u8] = b"rel/gpu_drv/r580/r582_73-627";
pub const DRIVER_BRANCH: &[u8] = b"r582_73";
pub const TITLE: &[u8] = b"Private r582_73 rel/gpu_drv/r580/r582_73-627 unknown";
pub const CHANGELIST: u32 = 0x024a_e753;
/// The same three strings with their terminators, as 0x101 copies them out.
pub const DRIVER_VERSION_Z: &[u8] = b"580.178.04\0";
pub const VERSION_Z: &[u8] = b"rel/gpu_drv/r580/r582_73-627\0";
pub const TITLE_Z: &[u8] = b"Private r582_73 rel/gpu_drv/r580/r582_73-627 unknown\0";

const MAX_DRIVER_VERSION_LEN: usize = 63;
static DRIVER_VERSION_OVERRIDE: [AtomicU8; 64] = [const { AtomicU8::new(0) }; 64];
static DRIVER_VERSION_OVERRIDE_LEN: AtomicUsize = AtomicUsize::new(0);

/// Sets an optional runtime override for the reported driver version string (e.g.
/// `driver_version=580.196.07` for hosts running newer 580.x userspace). Pass an empty
/// slice to revert to the default `580.178.04`.
pub fn set_driver_version_override(version: &[u8]) {
    let mut len = 0usize;
    for &b in version.iter().take(MAX_DRIVER_VERSION_LEN) {
        if b == 0 {
            break;
        }
        DRIVER_VERSION_OVERRIDE[len].store(b, Ordering::Relaxed);
        len += 1;
    }
    DRIVER_VERSION_OVERRIDE[len].store(0, Ordering::Relaxed);
    DRIVER_VERSION_OVERRIDE_LEN.store(len, Ordering::Release);
}

/// Copies the active driver version string (with trailing NUL) into `out` and returns
/// its byte length excluding the NUL terminator.
pub fn copy_driver_version(out: &mut [u8; 64]) -> usize {
    let len = DRIVER_VERSION_OVERRIDE_LEN.load(Ordering::Acquire);
    if len == 0 {
        let mut i = 0usize;
        while i < DRIVER_VERSION.len() {
            out[i] = core::hint::black_box(DRIVER_VERSION[i]);
            i += 1;
        }
        out[DRIVER_VERSION.len()] = 0;
        return DRIVER_VERSION.len();
    }
    let clamped = len.min(MAX_DRIVER_VERSION_LEN);
    let mut i = 0usize;
    while i < clamped {
        out[i] = core::hint::black_box(DRIVER_VERSION_OVERRIDE[i].load(Ordering::Relaxed));
        i += 1;
    }
    out[clamped] = 0;
    clamped
}

/// One entry of the GPU manager's probed table (`gpumgr+0x48`, 0x48 bytes each, 32 slots).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ProbedGpu {
    /// `gpuGenerate32BitId`: domain << 16 | bus << 8 | slot.
    pub gpu_id: u32,
    /// Entry field +4, returned in the third array of 0x214 (offset 0x100). It is absent
    /// from the public structure; the original returned 0 for every V100 of the capture.
    pub extra: u32,
    /// Entry byte +0x13: the GPU was excluded by the administrator.
    pub excluded: bool,
}

/// Inputs of `_nv031410rm` (gpumgrGetGpuIdInfoV2) from one attached GPU object.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AttachedGpu {
    /// GPU+0xca4.
    pub gpu_id: u32,
    /// GPU+0xc9c; also the bit of the attached mask.
    pub gpu_instance: u32,
    /// GPU+0xcac. The original refuses the query when this is 32.
    pub device_instance: u32,
    /// GPU+0xcb0.
    pub subdevice_instance: u32,
    /// GPU+0xca8.
    pub board_id: u32,
    /// GPU+0xcb4, reported only when `ats` is set.
    pub numa_id: u32,
    /// GPU+0x1e50.
    pub sli_status: u32,
    pub flags: IdFlags,
}

/// The conditions behind `gpuFlags`. Names follow the public
/// `NV0000_CTRL_GPU_ID_INFO_*` fields where the bit exists there.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct IdFlags {
    /// `_nv049700rm(gpu)`: bit 6 (ATS_ENABLED) and the NUMA id.
    pub ats: bool,
    /// `_nv030934rm(gpu) & 1`: bit 0 (IN_USE).
    pub in_use: bool,
    /// `_nv031447rm(gpu) > 1`: bit 1 (LINKED_INTO_SLI_DEVICE).
    pub sli_linked: bool,
    /// GPU+0x94c: bit 2 (MOBILE).
    pub mobile: bool,
    /// GPU+0x90f: bit 3 (BOOT_MASTER).
    pub primary: bool,
    /// `_nv030277rm(gpu)` is 1 or 2: bit 4. The bit has no public name; the original set
    /// it for every V100 of the capture.
    pub bit4: bool,
    /// GPU+0xc98 or GPU+0x92b: bit 5 (SOC).
    pub soc: bool,
    /// GPU+0x92b alone (zero framebuffer): SOC_TYPE 2 when nothing else selects a type.
    pub zero_fb: bool,
    /// GPU+0x921: SOC_TYPE 1.
    pub soc_display: bool,
    /// GPU+0x978 with GPU+0x1f58 non-null: SOC_TYPE 3.
    pub soc_display_igpu: bool,
}

impl IdFlags {
    pub fn word(&self) -> u32 {
        let mut flags = 0;
        if self.ats {
            flags |= 0x40;
        }
        flags |= u32::from(self.in_use);
        flags |= u32::from(self.sli_linked) << 1;
        flags |= u32::from(self.mobile) << 2;
        flags |= u32::from(self.primary) << 3;
        flags |= u32::from(self.bit4) << 4;
        if self.soc || self.zero_fb {
            flags |= 0x20;
        }
        let soc_type = if self.soc_display {
            1
        } else if self.soc_display_igpu {
            3
        } else if self.zero_fb {
            2
        } else {
            0
        };
        flags | soc_type << 7
    }
}

/// The system state the client controls report.
pub trait SystemView {
    /// Probed table in slot order; `None` ends it. At most [`MAX_GPUS`] entries are read.
    fn probed(&self, index: usize) -> Option<ProbedGpu>;
    /// Attached GPUs in ascending GPU-instance order; `None` ends it.
    fn attached(&self, index: usize) -> Option<AttachedGpu>;
    /// `os_imex_channel_count()` when `os_imex_channel_is_supported`, otherwise 0.
    fn imex_channel_count(&self) -> u32;
    /// System property +0x7e (RM test-only code enabled).
    fn test_only_code(&self) -> bool {
        false
    }
    /// System property +0x67, reported by 0x27b.
    fn memop(&self) -> bool {
        false
    }
    /// Configurable PCIe P2P override (`force_p2p`, default `0x11`; `0x211` adds P2P Atomics).
    fn force_p2p(&self) -> u32 {
        FORCE_P2P_DEFAULT
    }
    /// 6-bit mask of active NVLink links from `local_gpu` to `remote_gpu` (0 if PCIe-only).
    fn nvlink_link_mask(&self, _local_gpu: u32, _remote_gpu: u32) -> u8 {
        0
    }
    /// True when PCIe peer access between the two GPUs must be reported unsupported. Stock
    /// reports GM10x (Tesla M10 dies) as GPU-not-supported (`nvidia-smi topo -p2p r` = GNS);
    /// advertising BAR1 P2P there made the first direct peer copy hang (hwtest 29cs).
    fn pcie_p2p_unsupported(&self, _gpu_a: u32, _gpu_b: u32) -> bool {
        false
    }
    /// System properties +0x6c, +0x6d and +0x6e, which select the fabric status of 0x136.
    fn fabric(&self) -> [bool; 3] {
        [false; 3]
    }
    /// PCI `(domain, bus, slot)` for a probed GPU (`_nv031429rm`, 0x21b).
    fn pci_info(&self, gpu_id: u32) -> Option<(u32, u16, u16)> {
        (0..MAX_GPUS)
            .map_while(|index| self.probed(index))
            .find(|gpu| gpu.gpu_id == gpu_id)
            .map(|gpu| {
                (
                    gpu.gpu_id >> 16,
                    ((gpu.gpu_id >> 8) & 0xff) as u16,
                    (gpu.gpu_id & 0xff) as u16,
                )
            })
    }
}

/// 0x21b `NV0000_CTRL_CMD_GPU_GET_PCI_INFO` (`_nv019632rm` -> `_nv031429rm`, 12 bytes):
/// input `gpuId` (+0), outputs `domain` (+4, u32), `bus` (+8, u16), `slot` (+10, u16).
pub fn get_pci_info<S: SystemView>(system: &S, params: &mut [u8]) -> NvStatus {
    let gpu_id = get(params, 0);
    let Some((domain, bus, slot)) = system.pci_info(gpu_id) else {
        return status::OBJECT_NOT_FOUND;
    };
    put(params, 4, domain);
    params[8..10].copy_from_slice(&bus.to_le_bytes());
    params[10..12].copy_from_slice(&slot.to_le_bytes());
    status::OK
}

/// 0x279 `NV0000_CTRL_CMD_GPU_QUERY_DRAIN_STATE` (`_nv019647rm` -> `_nv031472rm`, 12 bytes):
/// input `gpuId` (+0), outputs `drainState` (+4, u32) and `flags` (+8, u32) from the probed
/// GPU table (`gpumgr+0x48`, +0x59 / +0x5a). Returns `OBJECT_NOT_FOUND` (0x57) for an unknown id.
pub fn query_drain_state<S: SystemView>(system: &S, params: &mut [u8]) -> NvStatus {
    let gpu_id = get(params, 0);
    let found = (0..MAX_GPUS)
        .map_while(|index| system.probed(index))
        .any(|gpu| gpu.gpu_id == gpu_id);
    if !found {
        return status::OBJECT_NOT_FOUND;
    }
    put(params, 4, 0);
    put(params, 8, 0);
    status::OK
}

/// 0x289 `NV0000_CTRL_CMD_GPU_WAIT_ATTACH_NODES` (`_nv019617rm` -> `_nv031430rm`, 4 bytes):
/// validates that `gpuId` (+0) is present in the non-excluded probed GPU list; returns
/// `OK` if found or `INVALID_ARGUMENT` (0x1f) otherwise.
pub fn wait_attach_nodes<S: SystemView>(system: &S, params: &[u8]) -> NvStatus {
    let gpu_id = get(params, 0);
    if is_listed(system, gpu_id) {
        status::OK
    } else {
        status::INVALID_ARGUMENT
    }
}

/// 0x27b `NV0000_CTRL_CMD_GPU_GET_MEMOP_ENABLE` (4 bytes): the system property +0x67.
pub fn memop_enable<S: SystemView>(system: &S, params: &mut [u8]) -> NvStatus {
    put(params, 0, u32::from(system.memop()));
    status::OK
}

/// 0x136 `NV0000_CTRL_CMD_SYSTEM_GET_FABRIC_STATUS` (4 bytes). Without property +0x6c the
/// answer is 1; with it 4 when +0x6d is set, otherwise 3 or 2 by +0x6e.
pub fn fabric_status<S: SystemView>(system: &S, params: &mut [u8]) -> NvStatus {
    let [manager, d, e] = system.fabric();
    let value = match (manager, d, e) {
        (false, _, _) => 1,
        (true, true, _) => 4,
        (true, false, true) => 3,
        (true, false, false) => 2,
    };
    put(params, 0, value);
    status::OK
}

/// 0x216 `NV0000_CTRL_CMD_GPU_DETACH_IDS` (128 bytes). The closed handler looks at the
/// first id only: `NV0000_CTRL_GPU_DETACH_ALL_ATTACHED_IDS` (0xffff) and the list
/// terminator pass, any other value has to be an attached GPU. Nothing is detached: on
/// Linux a GPU leaves the attached table when its device node is closed for the last time.
pub fn detach_ids<S: SystemView>(system: &S, params: &mut [u8]) -> NvStatus {
    let first = get(params, 0);
    if first == ATTACH_ALL_PROBED || first == INVALID_ID || find_attached(system, first).is_some() {
        status::OK
    } else {
        status::INVALID_ARGUMENT
    }
}

fn put(params: &mut [u8], offset: usize, value: u32) {
    params[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
}

fn get(params: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes(params[offset..offset + 4].try_into().unwrap())
}

/// 0x1f0 `NV0000_CTRL_CMD_SYSTEM_GET_FEATURES` (4 bytes). Bit 0 is always set by the closed
/// handler; bit 3 needs IMEX channels; bit 4 the test-only-code property.
pub fn features<S: SystemView>(system: &S, params: &mut [u8]) -> NvStatus {
    let mut mask = 1;
    if system.imex_channel_count() != 0 {
        mask |= 8;
    }
    if system.test_only_code() {
        mask |= 0x10;
    }
    put(params, 0, mask);
    status::OK
}

/// 0x214 `NV0000_CTRL_CMD_GPU_GET_PROBED_IDS` (384 bytes): `gpuIds[32]`, `excludedGpuIds[32]`
/// and a third array at 0x100 that is written only for the listed GPUs.
pub fn probed_ids<S: SystemView>(system: &S, params: &mut [u8]) -> NvStatus {
    let (mut listed, mut excluded) = (0, 0);
    for index in 0..MAX_GPUS {
        let Some(gpu) = system.probed(index) else {
            break;
        };
        if gpu.excluded {
            put(params, 0x80 + 4 * excluded, gpu.gpu_id);
            excluded += 1;
        } else {
            put(params, 4 * listed, gpu.gpu_id);
            put(params, 0x100 + 4 * listed, gpu.extra);
            listed += 1;
        }
    }
    for index in listed..MAX_GPUS {
        put(params, 4 * index, INVALID_ID);
    }
    for index in excluded..MAX_GPUS {
        put(params, 0x80 + 4 * index, INVALID_ID);
    }
    status::OK
}

fn is_listed<S: SystemView>(system: &S, gpu_id: u32) -> bool {
    (0..MAX_GPUS)
        .map_while(|index| system.probed(index))
        .any(|gpu| !gpu.excluded && gpu.gpu_id == gpu_id)
}

/// 0x215 `NV0000_CTRL_CMD_GPU_ATTACH_IDS` (132 bytes). On Linux this only validates the
/// ids against the probed list; the adapter is initialized by opening its device node.
pub fn attach_ids<S: SystemView>(system: &S, params: &mut [u8]) -> NvStatus {
    if get(params, 0) == ATTACH_ALL_PROBED {
        return status::OK;
    }
    for index in 0..MAX_GPUS {
        let gpu_id = get(params, 4 * index);
        if gpu_id == INVALID_ID {
            break;
        }
        if !is_listed(system, gpu_id) {
            return status::INVALID_ARGUMENT;
        }
    }
    status::OK
}

/// 0x127 `NV0000_CTRL_CMD_P2P_GET_CAPS_V2` (`_nv019707rm` [A][O], 176 bytes).
pub fn p2p_get_caps_v2<S: SystemView>(system: &S, params: &mut [u8]) -> NvStatus {
    if params.len() < 176 {
        return status::INVALID_PARAM_STRUCT;
    }
    let raw_count = get(params, 0x80) as usize;
    if raw_count == 0 || raw_count > MAX_GPUS {
        return status::INVALID_ARGUMENT;
    }
    for i in 0..raw_count {
        if find_attached(system, get(params, 4 * i)).is_none() {
            return status::INVALID_ARGUMENT;
        }
    }
    let gpu_count = if raw_count == 2 && get(params, 0) == get(params, 4) {
        1
    } else {
        raw_count
    };
    put(params, 0x88, 0);
    put(params, 0x8c, 0);
    if gpu_count == 1 {
        // Observed on stock Tesla V100 (`0000:1a:00.0`): caps=0x67, status[2,3,7,8]=5.
        put(params, 0x84, 0x67);
        const SINGLE_STATUS: [u8; 12] = [0, 0, 5, 5, 0, 0, 0, 5, 5, 0, 0, 0];
        for (i, &b) in SINGLE_STATUS.iter().enumerate() {
            params[0x90 + i] = core::hint::black_box(b);
        }
    } else {
        let mut all_nvlink = true;
        for a in 0..raw_count {
            let id_a = get(params, 4 * a);
            for b in 0..raw_count {
                let id_b = get(params, 4 * b);
                if id_a != id_b && system.nvlink_link_mask(id_a, id_b) == 0 {
                    all_nvlink = false;
                }
            }
        }
        if all_nvlink {
            // Active GV100 NVLink 2.0 P2P: READ (0x01) | WRITE (0x02) | NVLINK (0x08) | ATOMICS (0x10).
            put(params, 0x84, 0x1b);
            // Optimal 2-PCE NVLink P2P LCEs on GV100 (`LCE 4` = PCE 2+3, `LCE 5` = PCE 4+5).
            put(params, 0x88, 0x30); // p2pOptimalReadCEs
            put(params, 0x8c, 0x30); // p2pOptimalWriteCEs
            const NVLINK_STATUS: [u8; 12] = [0, 0, 0, 0, 0, 5, 0, 5, 5, 0, 0, 0];
            for (i, &b) in NVLINK_STATUS.iter().enumerate() {
                params[0x90 + i] = core::hint::black_box(b);
            }
        } else if pcie_p2p_unsupported_any(system, params, raw_count) {
            // No caps; READ, WRITE, PROP and PCI report GPU_NOT_SUPPORTED (2).
            put(params, 0x84, 0);
            const GNS_STATUS: [u8; 12] = [2, 2, 5, 5, 2, 5, 2, 5, 5, 0, 0, 0];
            for (i, &b) in GNS_STATUS.iter().enumerate() {
                params[0x90 + i] = core::hint::black_box(b);
            }
        } else {
            // Exact `_nv000117rm` PCIe BAR1 P2P path (`p2p_type == 1`):
            // READ (0x1) | WRITE (0x2) | PCI (0x4) | BAR1 (0x40) = 0x47; no LOOPBACK (0x20).
            // Opt-in `force_p2p=0x211` also sets ATOMICS_SUPPORTED (0x10 -> 0x57).
            let atomics = (system.force_p2p() & FORCE_P2P_ATOMICS_BIT) != 0;
            let peer_caps = 0x47
                | if atomics {
                    P2P_CAPS_ATOMICS_SUPPORTED
                } else {
                    0
                };
            put(params, 0x84, peer_caps);
            const PEER_STATUS: [u8; 12] = [0, 0, 5, 5, 0, 5, 0, 5, 5, 0, 0, 0];
            for (i, &b) in PEER_STATUS.iter().enumerate() {
                params[0x90 + i] = core::hint::black_box(b);
            }
        }
    }
    // 0x12b (`NV0000_CTRL_CMD_SYSTEM_GET_P2P_CAPS_V2`, 8348 bytes): fill busPeerIds (+0x9c)
    // and busEgmPeerIds (+0x109c) with BUS_INVALID_PEER (0xffffffff), except valid peer pairs.
    if params.len() >= 8348 {
        for off in (0x9c..8348).step_by(4) {
            put(params, off, INVALID_ID);
        }
        if gpu_count > 1 && !pcie_p2p_unsupported_any(system, params, raw_count) {
            for a in 0..raw_count {
                let id_a = get(params, 4 * a);
                for b in 0..raw_count {
                    let id_b = get(params, 4 * b);
                    if id_a != id_b {
                        put(params, 0x9c + 4 * (a * MAX_GPUS + b), 0);
                    }
                }
            }
        }
    }
    status::OK
}

/// 0x201 `NV0000_CTRL_CMD_GPU_GET_ATTACHED_IDS` (128 bytes).
pub fn attached_ids<S: SystemView>(system: &S, params: &mut [u8]) -> NvStatus {
    let mut count = 0;
    while count < MAX_GPUS {
        let Some(gpu) = system.attached(count) else {
            break;
        };
        put(params, 4 * count, gpu.gpu_id);
        count += 1;
    }
    for index in count..MAX_GPUS {
        put(params, 4 * index, INVALID_ID);
    }
    status::OK
}

fn find_attached<S: SystemView>(system: &S, gpu_id: u32) -> Option<AttachedGpu> {
    (0..MAX_GPUS)
        .map_while(|index| system.attached(index))
        .find(|gpu| gpu.gpu_id == gpu_id)
}

/// The eight words of `NV0000_CTRL_GPU_GET_ID_INFO_V2_PARAMS` after `gpuId`.
fn id_words<S: SystemView>(system: &S, gpu_id: u32) -> Result<[u32; 7], NvStatus> {
    let gpu = find_attached(system, gpu_id).ok_or(status::INVALID_ARGUMENT)?;
    if gpu.device_instance == 32 {
        return Err(status::INVALID_ARGUMENT);
    }
    Ok([
        gpu.flags.word(),
        gpu.device_instance,
        gpu.subdevice_instance,
        gpu.sli_status,
        gpu.board_id,
        gpu.gpu_instance,
        if gpu.flags.ats {
            gpu.numa_id
        } else {
            INVALID_ID
        },
    ])
}

/// 0x205 `NV0000_CTRL_CMD_GPU_GET_ID_INFO_V2` (32 bytes). A GPU that is not attached is an
/// invalid argument and leaves the block untouched.
pub fn id_info_v2<S: SystemView>(system: &S, params: &mut [u8]) -> NvStatus {
    match id_words(system, get(params, 0)) {
        Ok(words) => {
            for (index, word) in words.iter().enumerate() {
                put(params, 4 + 4 * index, *word);
            }
            status::OK
        }
        Err(status) => status,
    }
}

/// 0x202 `NV0000_CTRL_CMD_GPU_GET_ID_INFO` (40 bytes): the V2 answer around the unused
/// `szName` pointer at 0x10, which is left as the caller sent it.
pub fn id_info<S: SystemView>(system: &S, params: &mut [u8]) -> NvStatus {
    match id_words(system, get(params, 0)) {
        Ok(words) => {
            put(params, 4, words[0]);
            put(params, 8, words[1]);
            put(params, 0xc, words[2]);
            put(params, 0x18, words[3]);
            put(params, 0x1c, words[4]);
            put(params, 0x20, words[5]);
            put(params, 0x24, words[6]);
            status::OK
        }
        Err(status) => status,
    }
}

/// 0x288 `NV0000_CTRL_CMD_GPU_GET_ACTIVE_DEVICE_IDS` (3076 bytes). The original walks the
/// probed list and, per GPU, its MIG instance table (`gpumgr+0x3e130`); a GPU without
/// instances gets one record with both instance ids invalid. GV100 has no MIG, so only that
/// record is produced here.
pub fn active_device_ids<S: SystemView>(system: &S, params: &mut [u8]) -> NvStatus {
    let mut count = 0;
    for index in 0..MAX_GPUS {
        let Some(gpu) = system.probed(index) else {
            break;
        };
        if gpu.excluded {
            continue;
        }
        let record = 4 + 12 * count;
        put(params, record, gpu.gpu_id);
        put(params, record + 4, INVALID_ID);
        put(params, record + 8, INVALID_ID);
        count += 1;
    }
    put(params, 0, count as u32);
    status::OK
}

/// 0xa04 `NV0000_CTRL_CMD_SYNC_GPU_BOOST_GROUP_INFO` (2244 bytes): the group count followed
/// by one record per defined group. This driver defines no boost groups, so only the count
/// is written, as the original does for an empty manager.
pub fn boost_group_info(params: &mut [u8]) -> NvStatus {
    put(params, 0, 0);
    status::OK
}

/// Any pair of distinct GPUs in the 0x127 `gpuIds` list without PCIe peer support.
fn pcie_p2p_unsupported_any<S: SystemView + ?Sized>(
    system: &S,
    params: &[u8],
    count: usize,
) -> bool {
    (0..count).any(|a| {
        (0..count).any(|b| {
            let (id_a, id_b) = (get(params, 4 * a), get(params, 4 * b));
            id_a != id_b && system.pcie_p2p_unsupported(id_a, id_b)
        })
    })
}

/// 0x13a `NV0000_CTRL_CMD_SYSTEM_GET_P2P_CAPS_MATRIX` (`_nv019705rm`, 1352 bytes):
/// `grpACount` (+0), `grpBCount` (+4), `gpuIdGrpA[8]` (+8), `gpuIdGrpB[8]` (+40),
/// `p2pCaps[8][8]` (+72), `p2pOptimalReadCEs[8][8]` (+328), `p2pOptimalWriteCEs[8][8]` (+584),
/// `p2pCapsStatus[8][8]` (+840). Self-entries report loopback caps (`0x67` on GV100).
pub fn p2p_caps_matrix(system: &dyn SystemView, params: &mut [u8]) -> NvStatus {
    let count_a = get(params, 0) as usize;
    let count_b = get(params, 4) as usize;
    if count_a == 0 || count_a > 8 || count_b > 8 {
        return status::INVALID_ARGUMENT;
    }
    for byte in &mut params[72..1352] {
        *byte = core::hint::black_box(0);
    }
    let is_attached = |id: u32| {
        (0..MAX_GPUS)
            .filter_map(|i| system.attached(i))
            .any(|g| g.gpu_id == id)
    };
    let effective_b = if count_b == 0 { count_a } else { count_b };
    for a in 0..count_a {
        let id_a = get(params, 8 + 4 * a);
        if !is_attached(id_a) {
            return status::INVALID_ARGUMENT;
        }
        for b in 0..effective_b {
            let id_b = if count_b == 0 {
                get(params, 8 + 4 * b)
            } else {
                get(params, 40 + 4 * b)
            };
            if !is_attached(id_b) {
                return status::INVALID_ARGUMENT;
            }
            let idx = a * 8 + b;
            if id_a == id_b {
                put(params, 72 + 4 * idx, 0x67);
            } else {
                let nvl_mask = system.nvlink_link_mask(id_a, id_b);
                if nvl_mask != 0 {
                    // Active GV100 NVLink 2.0 peer: READ | WRITE | NVLINK | ATOMICS (0x1b).
                    // Dual-V100 NV6 (6 links to 1 peer, #165): LCE 4 has 5 PCEs (`0x10`).
                    // Multi-peer SXM2 mesh (2 links/peer): LCE 4 + LCE 5 (`0x30`).
                    let ce_mask = if nvl_mask.count_ones() >= 6 {
                        0x10
                    } else {
                        0x30
                    };
                    put(params, 72 + 4 * idx, 0x1b);
                    put(params, 328 + 4 * idx, ce_mask); // p2pOptimalReadCEs
                    put(params, 584 + 4 * idx, ce_mask); // p2pOptimalWriteCEs
                } else if system.pcie_p2p_unsupported(id_a, id_b) {
                    // GPU_NOT_SUPPORTED: no caps (the matrix was zeroed above).
                } else {
                    let peer_caps = 0x47
                        | if (system.force_p2p() & FORCE_P2P_ATOMICS_BIT) != 0 {
                            P2P_CAPS_ATOMICS_SUPPORTED
                        } else {
                            0
                        };
                    put(params, 72 + 4 * idx, peer_caps);
                }
            }
        }
    }
    status::OK
}

/// 0x0b02 `_nv019613rm` -> `_nv031290rm` (`NV0000_CTRL_CMD_GPU_GET_ACCOUNTING_STATE`,
/// 12 bytes): `gpuId` (+0), `pid` (+4), `state` (+8; 1 = Disabled when GPU+0x95c == 0).
pub fn get_accounting_state(system: &dyn SystemView, params: &mut [u8]) -> NvStatus {
    if params.len() < 12 {
        return status::INVALID_PARAM_STRUCT;
    }
    let gpu_id = get(params, 0);
    let attached = (0..MAX_GPUS)
        .filter_map(|i| system.attached(i))
        .any(|g| g.gpu_id == gpu_id);
    if !attached {
        return status::INVALID_ARGUMENT;
    }
    put(params, 8, 1); // Disabled
    status::OK
}

/// The destination is already zero, which terminates the string.
fn put_string(params: &mut [u8], offset: usize, text: &[u8]) {
    for (target, byte) in params[offset..].iter_mut().zip(text) {
        *target = core::hint::black_box(*byte);
    }
}

/// 0x13e `NV0000_CTRL_CMD_SYSTEM_GET_BUILD_VERSION_V2` (1032 bytes). The original clears
/// the block before filling the four 256-byte strings and the two changelist numbers.
pub fn build_version_v2(params: &mut [u8]) -> NvStatus {
    for byte in params.iter_mut() {
        *byte = core::hint::black_box(0);
    }
    let mut ver = [0u8; 64];
    let ver_len = copy_driver_version(&mut ver);
    put_string(params, 0, &ver[..ver_len]);
    put_string(params, 256, VERSION);
    put_string(params, 512, DRIVER_BRANCH);
    put_string(params, 768, TITLE);
    put(params, 1024, CHANGELIST);
    put(params, 1028, CHANGELIST);
    status::OK
}

/// A buffer the caller named inside its parameter block and that the adapter must write.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct UserWrite {
    pub address: u64,
    pub text: &'static [u8],
}

/// The three string copies of 0x101. Each `text` ends with its terminator.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct UserWrites {
    pub writes: [UserWrite; 3],
    pub count: usize,
}

/// 0x101 `NV0000_CTRL_CMD_SYSTEM_GET_BUILD_VERSION` (40 bytes, deprecated): `sizeOfStrings`,
/// three user buffers, two changelist numbers. With any buffer null the call is a size
/// query: it stores the longest string's length with its terminator and nothing else. A
/// smaller `sizeOfStrings` is INVALID_PARAM_STRUCT and nothing is written. Otherwise the
/// three strings are copied and the changelist numbers stored.
pub fn build_version(params: &mut [u8], writes: &mut UserWrites) -> NvStatus {
    writes.count = 0;
    let texts = [DRIVER_VERSION_Z, VERSION_Z, TITLE_Z];
    let required = TITLE_Z
        .len()
        .max(VERSION_Z.len())
        .max(DRIVER_VERSION_Z.len());
    let mut addresses = [0u64; 3];
    for (index, address) in addresses.iter_mut().enumerate() {
        let field = 8 + 8 * index;
        *address = u64::from_le_bytes(params[field..field + 8].try_into().unwrap());
    }
    if addresses.contains(&0) {
        put(params, 0, required as u32);
        return status::OK;
    }
    if (get(params, 0) as usize) < required {
        return status::INVALID_PARAM_STRUCT;
    }
    for (index, text) in texts.into_iter().enumerate() {
        writes.writes[index] = UserWrite {
            address: addresses[index],
            text,
        };
    }
    writes.count = 3;
    put(params, 32, CHANGELIST);
    put(params, 36, CHANGELIST);
    status::OK
}

pub const SHARE_TYPE_CLIENT: u16 = 3;
pub const SHARE_TYPE_MAX: u16 = 8;
pub const SHARE_ACTION_REVOKE: u8 = 1;
pub const SHARE_ACTION_REQUIRE: u8 = 2;
pub const SHARE_ACTION_COMPOSE: u8 = 4;
pub const SHARE_ENTRIES: usize = 8;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SharePolicy {
    pub target: u32,
    pub access_mask: u32,
    pub kind: u16,
    pub action: u8,
}

impl SharePolicy {
    pub fn decode(params: &[u8]) -> Self {
        Self {
            target: get(params, 0),
            access_mask: get(params, 4),
            kind: u16::from_le_bytes([params[8], params[9]]),
            action: params[10],
        }
    }
    fn same_key(&self, other: &Self) -> bool {
        self.kind == other.kind
            && self.target == other.target
            && (self.action ^ other.action) & SHARE_ACTION_REQUIRE == 0
    }
}

/// The client's inherited share policies, as the public `clientShareResource_IMPL` and
/// `rsShareListInsert`/`rsShareListRemove` keep them. Nothing in this slice reads the list
/// (no object can be duplicated or shared yet); only the status of 0xd04 is checked against
/// the original.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ShareList {
    entries: [Option<SharePolicy>; SHARE_ENTRIES],
}

impl ShareList {
    pub const fn new() -> Self {
        Self {
            entries: [None; SHARE_ENTRIES],
        }
    }
    pub fn entries(&self) -> impl Iterator<Item = &SharePolicy> {
        self.entries.iter().flatten()
    }
    fn apply(&mut self, policy: &SharePolicy) -> NvStatus {
        if policy.action & SHARE_ACTION_COMPOSE == 0 {
            for entry in self.entries.iter_mut() {
                *entry = core::hint::black_box(None);
            }
        }
        let found = self
            .entries
            .iter_mut()
            .flatten()
            .find(|entry| entry.same_key(policy));
        if policy.action & SHARE_ACTION_REVOKE != 0 {
            if let Some(entry) = found {
                entry.access_mask &= !policy.access_mask;
            }
            return status::OK;
        }
        if let Some(entry) = found {
            entry.access_mask |= policy.access_mask;
            return status::OK;
        }
        match self.entries.iter_mut().find(|entry| entry.is_none()) {
            Some(slot) => {
                *slot = Some(*policy);
                status::OK
            }
            None => status::NO_MEMORY,
        }
    }
    /// 0xd04 `NV0000_CTRL_CMD_CLIENT_SET_INHERITED_SHARE_POLICY` (12 bytes) on the client
    /// `own`. `client_exists` answers whether a handle names a live client: a policy of
    /// type CLIENT that is not a revocation and targets another client needs that client
    /// (the original takes a back reference on it), otherwise INVALID_OBJECT_HANDLE.
    pub fn set_inherited(
        &mut self,
        own: u32,
        params: &[u8],
        client_exists: impl Fn(u32) -> bool,
    ) -> NvStatus {
        let policy = SharePolicy::decode(params);
        if policy.kind >= SHARE_TYPE_MAX {
            return status::INVALID_ARGUMENT;
        }
        let result = self.apply(&policy);
        if result != status::OK {
            return result;
        }
        if policy.kind == SHARE_TYPE_CLIENT
            && policy.action & SHARE_ACTION_REVOKE == 0
            && policy.target != own
            && !client_exists(policy.target)
        {
            return status::INVALID_OBJECT_HANDLE;
        }
        status::OK
    }
}

impl Default for ShareList {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    pub struct Table {
        pub probed: &'static [ProbedGpu],
        pub attached: &'static [AttachedGpu],
        pub imex: u32,
    }
    impl SystemView for Table {
        fn probed(&self, index: usize) -> Option<ProbedGpu> {
            self.probed.get(index).copied()
        }
        fn attached(&self, index: usize) -> Option<AttachedGpu> {
            self.attached.get(index).copied()
        }
        fn imex_channel_count(&self) -> u32 {
            self.imex
        }
    }
    const ONE: Table = Table {
        probed: &[ProbedGpu {
            gpu_id: 0xb300,
            extra: 0,
            excluded: false,
        }],
        attached: &[],
        imex: 0,
    };
    #[test]
    fn one_probed_gpu_that_is_not_attached() {
        let mut block = [0xa5u8; 384];
        assert_eq!(probed_ids(&ONE, &mut block), status::OK);
        assert_eq!(get(&block, 0), 0xb300);
        assert_eq!(get(&block, 4), INVALID_ID);
        assert_eq!(get(&block, 0x80), INVALID_ID);
        assert_eq!(get(&block, 0x100), 0);
        assert_eq!(get(&block, 0x104), 0xa5a5_a5a5);
        let mut ids = [0xa5u8; 128];
        assert_eq!(attached_ids(&ONE, &mut ids), status::OK);
        assert!(ids.iter().all(|byte| *byte == 0xff));
        let mut info = [0u8; 32];
        put(&mut info, 0, 0xb300);
        assert_eq!(id_info_v2(&ONE, &mut info), status::INVALID_ARGUMENT);
        let mut active = [0xa5u8; 3076];
        assert_eq!(active_device_ids(&ONE, &mut active), status::OK);
        assert_eq!(get(&active, 0), 1);
        assert_eq!(get(&active, 4), 0xb300);
        assert_eq!(get(&active, 8), INVALID_ID);
        let mut attach = [0xffu8; 132];
        put(&mut attach, 0, 0xb300);
        assert_eq!(attach_ids(&ONE, &mut attach), status::OK);
        put(&mut attach, 4, 0x1a00);
        assert_eq!(attach_ids(&ONE, &mut attach), status::INVALID_ARGUMENT);
        let mut mask = [0u8; 4];
        assert_eq!(features(&ONE, &mut mask), status::OK);
        assert_eq!(mask, [1, 0, 0, 0]);
    }
    #[test]
    fn id_flags_of_the_captured_v100() {
        // The capture shows gpuFlags 0x10 before any client uses the GPU and 0x11 after.
        let mut flags = IdFlags {
            bit4: true,
            ..IdFlags::default()
        };
        assert_eq!(flags.word(), 0x10);
        flags.in_use = true;
        assert_eq!(flags.word(), 0x11);
    }
    #[test]
    fn build_version_buffer_rules() {
        let mut block = [0u8; 40];
        put(&mut block, 0, 0x50);
        for index in 0..3 {
            block[8 + 8 * index..16 + 8 * index]
                .copy_from_slice(&(0x1000u64 * (index as u64 + 1)).to_le_bytes());
        }
        let mut writes = UserWrites::default();
        assert_eq!(build_version(&mut block, &mut writes), status::OK);
        assert_eq!(writes.count, 3);
        assert_eq!(writes.writes[2].text, TITLE_Z);
        for (text, terminated) in [
            (DRIVER_VERSION, DRIVER_VERSION_Z),
            (VERSION, VERSION_Z),
            (TITLE, TITLE_Z),
        ] {
            assert_eq!(terminated.split_last(), Some((&0, text)));
        }
        assert_eq!(DRIVER_VERSION, nv_rs_abi::DRIVER_VERSION);
        assert_eq!(get(&block, 32), CHANGELIST);
        let mut short = block;
        put(&mut short, 0, 52);
        put(&mut short, 32, 0);
        assert_eq!(
            build_version(&mut short, &mut writes),
            status::INVALID_PARAM_STRUCT
        );
        assert_eq!(writes.count, 0);
        assert_eq!(get(&short, 32), 0);
        let mut query = block;
        query[16..24].fill(0);
        put(&mut query, 0, 4);
        put(&mut query, 32, 0);
        assert_eq!(build_version(&mut query, &mut writes), status::OK);
        assert_eq!((get(&query, 0), get(&query, 32), writes.count), (53, 0, 0));
    }
    #[test]
    fn share_policy_statuses() {
        let mut list = ShareList::new();
        let own = 0xc1d0_0000;
        let block = |target: u32, mask: u32, kind: u16, action: u8| {
            let mut bytes = [0u8; 12];
            put(&mut bytes, 0, target);
            put(&mut bytes, 4, mask);
            bytes[8..10].copy_from_slice(&kind.to_le_bytes());
            bytes[10] = action;
            bytes
        };
        assert_eq!(
            list.set_inherited(own, &block(own, 1, 4, 0), |_| false),
            status::OK
        );
        assert_eq!(
            list.set_inherited(own, &block(own, 4, 4, 4), |_| false),
            status::OK
        );
        assert_eq!(list.entries().count(), 1);
        assert_eq!(list.entries().next().unwrap().access_mask, 5);
        assert_eq!(
            list.set_inherited(own, &block(0, 1, 3, 0), |_| false),
            status::INVALID_OBJECT_HANDLE
        );
        assert_eq!(
            list.set_inherited(own, &block(0, 1, 3, 1), |_| false),
            status::OK
        );
        assert_eq!(
            list.set_inherited(own, &block(own, 1, 8, 0), |_| true),
            status::INVALID_ARGUMENT
        );
    }
    #[test]
    fn p2p_get_caps_v2_matches_nv019707rm_and_stock_v100() {
        struct OneGpu;
        impl SystemView for OneGpu {
            fn probed(&self, _: usize) -> Option<ProbedGpu> {
                None
            }
            fn attached(&self, i: usize) -> Option<AttachedGpu> {
                if i == 0 {
                    Some(AttachedGpu {
                        gpu_id: 0x1a00,
                        gpu_instance: 0,
                        device_instance: 0,
                        subdevice_instance: 0,
                        board_id: 0,
                        numa_id: INVALID_ID,
                        sli_status: 0,
                        flags: IdFlags::default(),
                    })
                } else {
                    None
                }
            }
            fn imex_channel_count(&self) -> u32 {
                0
            }
        }
        let mut buf = [0u8; 176];
        // gpuCount = 0 -> INVALID_ARGUMENT
        assert_eq!(p2p_get_caps_v2(&OneGpu, &mut buf), status::INVALID_ARGUMENT);
        // gpuCount = 1, unknown GPU -> INVALID_ARGUMENT
        put(&mut buf, 0, 0x9999);
        put(&mut buf, 0x80, 1);
        assert_eq!(p2p_get_caps_v2(&OneGpu, &mut buf), status::INVALID_ARGUMENT);
        // gpuCount = 1, attached GPU -> exact stock V100 reply
        put(&mut buf, 0, 0x1a00);
        assert_eq!(p2p_get_caps_v2(&OneGpu, &mut buf), status::OK);
        assert_eq!(get(&buf, 0x84), 0x67);
        assert_eq!(
            &buf[0x90..0xa0],
            &[0, 0, 5, 5, 0, 0, 0, 5, 5, 0, 0, 0, 0, 0, 0, 0]
        );
    }

    #[test]
    fn p2p_get_caps_v2_and_matrix_two_gpus_pcie_bar1() {
        struct TwoGpus;
        impl SystemView for TwoGpus {
            fn probed(&self, _: usize) -> Option<ProbedGpu> {
                None
            }
            fn attached(&self, i: usize) -> Option<AttachedGpu> {
                match i {
                    0 => Some(AttachedGpu {
                        gpu_id: 0x0100,
                        gpu_instance: 0,
                        device_instance: 0,
                        subdevice_instance: 0,
                        board_id: 0,
                        numa_id: INVALID_ID,
                        sli_status: 0,
                        flags: IdFlags::default(),
                    }),
                    1 => Some(AttachedGpu {
                        gpu_id: 0x0200,
                        gpu_instance: 1,
                        device_instance: 1,
                        subdevice_instance: 0,
                        board_id: 0,
                        numa_id: INVALID_ID,
                        sli_status: 0,
                        flags: IdFlags::default(),
                    }),
                    _ => None,
                }
            }
            fn imex_channel_count(&self) -> u32 {
                0
            }
        }
        let mut buf = [0u8; 176];
        put(&mut buf, 0, 0x0100);
        put(&mut buf, 4, 0x0200);
        put(&mut buf, 0x80, 2);
        assert_eq!(p2p_get_caps_v2(&TwoGpus, &mut buf), status::OK);
        assert_eq!(get(&buf, 0x84), 0x47);
        assert_eq!(
            &buf[0x90..0xa0],
            &[0, 0, 5, 5, 0, 5, 0, 5, 5, 0, 0, 0, 0, 0, 0, 0]
        );

        // Matrix query (0x13a)
        let mut mat = [0u8; 1352];
        put(&mut mat, 0, 2);
        put(&mut mat, 4, 0);
        put(&mut mat, 8, 0x0100);
        put(&mut mat, 12, 0x0200);
        assert_eq!(p2p_caps_matrix(&TwoGpus, &mut mat), status::OK);
        assert_eq!(get(&mat, 72), 0x67); // (0,0) loopback
        assert_eq!(get(&mat, 72 + 4), 0x47); // (0,1) PCIe BAR1 P2P
        assert_eq!(get(&mat, 72 + 4 * 8), 0x47); // (1,0) PCIe BAR1 P2P
        assert_eq!(get(&mat, 72 + 4 * 9), 0x67); // (1,1) loopback
    }

    #[test]
    fn p2p_get_caps_v2_and_matrix_gm10x_not_supported() {
        // Two GM107 dies (Tesla M10): no peer caps, READ/WRITE/PROP/PCI = GPU_NOT_SUPPORTED.
        struct TwoGm107;
        impl SystemView for TwoGm107 {
            fn probed(&self, _: usize) -> Option<ProbedGpu> {
                None
            }
            fn attached(&self, i: usize) -> Option<AttachedGpu> {
                (i < 2).then(|| AttachedGpu {
                    gpu_id: 0x0300 + 0x100 * i as u32,
                    gpu_instance: i as u32,
                    device_instance: i as u32,
                    subdevice_instance: 0,
                    board_id: 0,
                    numa_id: INVALID_ID,
                    sli_status: 0,
                    flags: IdFlags::default(),
                })
            }
            fn imex_channel_count(&self) -> u32 {
                0
            }
            fn pcie_p2p_unsupported(&self, _: u32, _: u32) -> bool {
                true
            }
        }
        let mut buf = [0u8; 8348];
        put(&mut buf, 0, 0x0300);
        put(&mut buf, 4, 0x0400);
        put(&mut buf, 0x80, 2);
        assert_eq!(p2p_get_caps_v2(&TwoGm107, &mut buf), status::OK);
        assert_eq!(get(&buf, 0x84), 0);
        assert_eq!(&buf[0x90..0x9c], &[2, 2, 5, 5, 2, 5, 2, 5, 5, 0, 0, 0]);
        assert_eq!(get(&buf, 0x9c + 4), INVALID_ID); // no bus peer id for (0,1)

        let mut mat = [0u8; 1352];
        put(&mut mat, 0, 2);
        put(&mut mat, 8, 0x0300);
        put(&mut mat, 12, 0x0400);
        assert_eq!(p2p_caps_matrix(&TwoGm107, &mut mat), status::OK);
        assert_eq!(get(&mat, 72), 0x67); // (0,0) loopback
        assert_eq!(get(&mat, 72 + 4), 0); // (0,1)
        assert_eq!(get(&mat, 72 + 4 * 8), 0); // (1,0)
    }

    #[test]
    fn p2p_get_caps_v2_and_matrix_force_p2p_atomics_opt_in() {
        struct TwoGpusAtomics;
        impl SystemView for TwoGpusAtomics {
            fn probed(&self, _: usize) -> Option<ProbedGpu> {
                None
            }
            fn attached(&self, index: usize) -> Option<AttachedGpu> {
                let ids = [0x0100, 0x0200];
                ids.get(index).map(|&gpu_id| AttachedGpu {
                    gpu_id,
                    gpu_instance: index as u32,
                    device_instance: index as u32,
                    subdevice_instance: 0,
                    board_id: 0,
                    numa_id: INVALID_ID,
                    sli_status: 0,
                    flags: IdFlags::default(),
                })
            }
            fn imex_channel_count(&self) -> u32 {
                0
            }
            fn force_p2p(&self) -> u32 {
                0x211
            }
        }
        let mut buf = [0u8; 176];
        put(&mut buf, 0, 0x0100);
        put(&mut buf, 4, 0x0200);
        put(&mut buf, 0x80, 2);
        assert_eq!(p2p_get_caps_v2(&TwoGpusAtomics, &mut buf), status::OK);
        assert_eq!(get(&buf, 0x84), 0x57); // 0x47 | ATOMICS (0x10)

        let mut mat = [0u8; 1352];
        put(&mut mat, 0, 2);
        put(&mut mat, 4, 0);
        put(&mut mat, 8, 0x0100);
        put(&mut mat, 12, 0x0200);
        assert_eq!(p2p_caps_matrix(&TwoGpusAtomics, &mut mat), status::OK);
        assert_eq!(get(&mat, 72), 0x67);
        assert_eq!(get(&mat, 72 + 4), 0x57);
        assert_eq!(get(&mat, 72 + 4 * 8), 0x57);
        assert_eq!(get(&mat, 72 + 4 * 9), 0x67);
    }
}
