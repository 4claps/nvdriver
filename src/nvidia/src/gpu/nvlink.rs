//! Multi-architecture NVLink 1.0–5.0 capabilities and link-state descriptors for NVIDIA 580.178.04
//! (Pascal GP100 through Blackwell GB100/GB202), plus exact `NV2080_CTRL_CMD_NVLINK_GET_NVLINK_CAPS`
//! (`0x20803001`, 48 bytes) encoding verified against stock Tesla V100-SXM2 (`0000:1a:00.0`).
use super::chip_arch::ArchFamily;
use nv_rs_abi::NvStatus;

/// `NV2080_CTRL_CMD_NVLINK_GET_NVLINK_CAPS` parameter block size (48 bytes).
pub const CAPS_PARAMS_BYTES: usize = 48;
/// `NV2080_CTRL_NVLINK_GET_NVLINK_STATUS_PARAMS` size in the 580.178.04 export table.
pub const STATUS_PARAMS_BYTES_580: usize = 13_344;

/// NVLink protocol version (`NV2080_CTRL_NVLINK_CAPS_NVLINK_VERSION_*`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum NvlinkVersion {
    None = 0,
    V1_0 = 1,
    V2_0 = 2,
    V2_2 = 3,
    V3_0 = 4,
    V3_1 = 5,
    V4_0 = 6,
    V5_0 = 7,
}

/// Hardware NVLink profile for one GPU architecture family.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NvlinkProfile {
    pub version: NvlinkVersion,
    pub max_links: u8,
    pub caps_tbl: u32,
}

impl NvlinkProfile {
    /// Exact `_nv047202rm` (`NV2080_CTRL_CMD_NVLINK_GET_NVLINK_CAPS`, `0x20803001`) `capsTbl`
    /// bitmask for a given NVLink protocol version when `bEnabled` (`KernelNvlink+0x288`) is set.
    pub const fn caps_tbl_for_version(version: NvlinkVersion, enabled: bool) -> u32 {
        let mut lo: u32 = match version {
            NvlinkVersion::None => return 0,
            NvlinkVersion::V1_0 => 0x0f,
            _ => 0x1f,
        };
        let mut hi: u32 = match version {
            NvlinkVersion::None => 0,
            NvlinkVersion::V1_0 | NvlinkVersion::V2_0 | NvlinkVersion::V2_2 => 0x01,
            NvlinkVersion::V3_0 | NvlinkVersion::V3_1 | NvlinkVersion::V4_0 => 0x05,
            NvlinkVersion::V5_0 => 0x03,
        };
        if enabled {
            hi |= 0x10;
        }
        lo |= hi << 8;
        lo
    }

    const fn protocol_metadata(version: NvlinkVersion, max_links: u8, enabled: bool) -> Self {
        Self {
            version,
            max_links,
            caps_tbl: Self::caps_tbl_for_version(version, enabled),
        }
    }

    /// Reuse a reviewed protocol with an explicit link limit and enabled
    /// state. This only constructs metadata, not link discovery or training.
    /// Preserve the mask representation (one u64) and reject inconsistent
    /// absent/present combinations.
    pub const fn for_protocol(
        version: NvlinkVersion,
        max_links: u8,
        enabled: bool,
    ) -> Option<Self> {
        match version {
            NvlinkVersion::None if max_links == 0 && !enabled => {
                Some(Self::protocol_metadata(version, max_links, enabled))
            }
            NvlinkVersion::None => None,
            _ if max_links > 0 && max_links < 64 => {
                Some(Self::protocol_metadata(version, max_links, enabled))
            }
            _ => None,
        }
    }

    /// Returns the NVLink hardware profile for `family`, verified against `_nv047202rm`.
    pub const fn for_family(family: ArchFamily) -> Self {
        let (version, max_links, enabled) = match family {
            // Kepler has no NVLink: the link was introduced with the Pascal
            // Tesla P100, and the 470.256.02 Kepler classes carry no link
            // capability.
            ArchFamily::Kepler | ArchFamily::Maxwell1 | ArchFamily::Maxwell2 | ArchFamily::Ada => {
                (NvlinkVersion::None, 0, false)
            }
            ArchFamily::Pascal => (NvlinkVersion::V1_0, 4, true),
            // V100-SXM2 stock capsTbl=0x111f, 6 links.
            ArchFamily::Volta => (NvlinkVersion::V2_0, 6, true),
            ArchFamily::Turing => (NvlinkVersion::V2_2, 2, true),
            ArchFamily::Ampere => (NvlinkVersion::V3_0, 12, true),
            ArchFamily::Hopper => (NvlinkVersion::V4_0, 18, true),
            ArchFamily::Blackwell1 | ArchFamily::Blackwell2 | ArchFamily::Rubin => {
                (NvlinkVersion::V5_0, 18, true)
            }
        };
        Self::protocol_metadata(version, max_links, enabled)
    }
}

/// Encodes `NV2080_CTRL_CMD_NVLINK_GET_NVLINK_CAPS` (`0x20803001`, 48 bytes).
///
/// Matches observed stock Tesla V100-SXM2 layout:
/// - `+0x00`: `capsTbl` (u32)
/// - `+0x04`: `[lowestNvlinkVer, highestNvlinkVer, lowestNciVer, highestNciVer]` (4 x u8)
/// - `+0x08`: `discoveredLinkMask` (legacy u32)
/// - `+0x0c`: `enabledLinkMask` (legacy u32)
/// - `+0x10`: `discoveredLinkMask` bitmask (`len: u32, pad: u32, mask: u64`)
/// - `+0x20`: `enabledLinkMask` bitmask (`len: u32, pad: u32, mask: u64`)
pub fn encode_caps(
    profile: NvlinkProfile,
    discovered_mask: u64,
    enabled_mask: u64,
    out: &mut [u8],
) -> NvStatus {
    if out.len() < CAPS_PARAMS_BYTES {
        return NvStatus(0x3a);
    }
    for b in out.iter_mut() {
        *b = core::hint::black_box(0);
    }
    let ver = profile.version as u8;
    let ver_word = u32::from_le_bytes([ver, ver, ver, ver]);
    let put32 = |buf: &mut [u8], off: usize, v: u32| {
        buf[off..off + 4].copy_from_slice(&v.to_le_bytes());
    };
    let put64 = |buf: &mut [u8], off: usize, v: u64| {
        buf[off..off + 8].copy_from_slice(&v.to_le_bytes());
    };
    put32(out, 0x00, profile.caps_tbl);
    put32(out, 0x04, ver_word);
    put32(out, 0x08, discovered_mask as u32);
    put32(out, 0x0c, enabled_mask as u32);
    if discovered_mask != 0 {
        put32(out, 0x10, 1);
        put64(out, 0x18, discovered_mask);
    }
    if enabled_mask != 0 {
        put32(out, 0x20, 1);
        put64(out, 0x28, enabled_mask);
    }
    NvStatus::OK
}

/// Encodes `NV2080_CTRL_CMD_NVLINK_GET_NVLINK_STATUS` (`0x20803002`, 13344 bytes)
/// header fields (`enabledLinkMask` u32 at `+0x00` and `NV2080_CTRL_NVLINK_LINK_MASK`
/// `{ len: u32, pad: u32, mask: u64 }` at `+0x08`).
pub fn encode_status(enabled_mask: u64, out: &mut [u8]) -> NvStatus {
    if out.len() < 24 {
        return NvStatus(0x3a);
    }
    for b in out.iter_mut() {
        *b = core::hint::black_box(0);
    }
    out[0x00..0x04].copy_from_slice(&(enabled_mask as u32).to_le_bytes());
    if enabled_mask != 0 {
        out[0x08..0x0c].copy_from_slice(&1u32.to_le_bytes());
        out[0x10..0x18].copy_from_slice(&enabled_mask.to_le_bytes());
    }
    NvStatus::OK
}

/// Whether 580.178.04 constructs a `KernelNvlink` child (class `0xce6818`, GPU+0x2320) on a
/// pre-GSP discrete chip, by `PMC_BOOT_0` architecture and implementation (as returned by
/// `GpuFacts::arch`). `None` for a chip the original's chip HAL (`_nv006052rm`) does not map.
///
/// The child is built from the chip's presence list (GPU+0x2e0, installed per chip HAL index
/// by `_nv005978rm` for PF_MONOLITHIC): only GP100 (`_nv030448rm`) and GV100 (`_nv030452rm`)
/// list class `0xce6818`; GM107 `_nv030444rm`, GM108 `_nv030445rm`, GM200/GM204
/// `_nv030446rm`, GM206 `_nv030447rm`, GP102/GP104 `_nv030449rm`, GP106/GP107
/// `_nv030450rm` and GP108 `_nv030451rm` do not. Present here means the object is built; the
/// PreInit sweep can still remove it at run time (`_nv042034rm`), which is not modelled.
pub const fn pre_gsp_kernel_nvlink_present(architecture: u32, implementation: u32) -> Option<bool> {
    match (architecture, implementation) {
        (0x130, 0) | (0x140, 0) => Some(true),
        (0x110, 7 | 8) | (0x120, 0 | 4 | 6) | (0x130, 2 | 4 | 6 | 7 | 8) => Some(false),
        _ => None,
    }
}

use crate::le::idx::zero;

/// `NV2080_CTRL_CMD_NVLINK_GET_NVLINK_CAPS` (`0x20803001`) when the GPU has no `KernelNvlink`:
/// `_nv047202rm` clears `enabledLinkMask` (+0x0c), the `enabledLinkMask` bitmask (+0x20, 16
/// bytes), `discoveredLinkMask` (+0x08) and its bitmask (+0x10, 16 bytes), finds GPU+0x2320
/// NULL and returns `NV_OK`. `capsTbl` and the version bytes (+0x00..+0x08) are not written.
pub fn encode_caps_without_kernel_nvlink(out: &mut [u8]) -> NvStatus {
    if out.len() < CAPS_PARAMS_BYTES {
        return NvStatus(0x3a);
    }
    zero(&mut out[0x08..0x30]);
    NvStatus::OK
}

/// `NV2080_CTRL_CMD_NVLINK_GET_NVLINK_STATUS` (`0x20803002`) when the GPU has no
/// `KernelNvlink` on bare metal (GPU+0xe00 clear; the virtual branch differs and is not
/// modelled), 580 layout: `_nv057433rm` writes `enabledLinkMask` (+0x00) = 0, clears the
/// link-mask struct at +0x08 (16 bytes) and returns `NV_OK`. Nothing else is written.
pub fn encode_status_without_kernel_nvlink(out: &mut [u8]) -> NvStatus {
    if out.len() < 24 {
        return NvStatus(0x3a);
    }
    zero(&mut out[0x00..0x04]);
    zero(&mut out[0x08..0x18]);
    NvStatus::OK
}

/// `NV2080_CTRL_CMD_NVLINK_GET_NVLINK_STATUS` (`0x20803002`) on a GPU that has NVLink but no
/// enabled link (Tesla P100 PCIe): `enabledLinkMask` 0, `enabledLinks.lenMasks` 1 (+0x08),
/// `enabledLinks.masks[0]` 0 and every `linkInfo` entry zero, as stock 580.178.04 answers on a
/// Tesla P100 PCIe 16 GB [O] (`ctrl2080nvlink.h` / `ctrl2080nvlink_common.h` layout).
pub fn encode_status_no_enabled_links(out: &mut [u8]) -> NvStatus {
    let st = encode_status(0, out);
    if st != NvStatus::OK {
        return st;
    }
    out[0x08] = 1;
    NvStatus::OK
}

/// Per-link live state for `encode_status_gv100`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct NvlinkLiveLinkInfo {
    pub active: bool,
    pub remote_gpu_id: u32,
    pub remote_link: u8,
}

/// Encodes full `NV2080_CTRL_CMD_NVLINK_GET_NVLINK_STATUS` (`0x20803002`, 13344 bytes)
/// for GV100 NVLink 2.0 using default V100-SXM2-32GB PCI identity (`0x1db5_10de`).
pub fn encode_status_gv100(
    local_gpu_id: u32,
    links: &[NvlinkLiveLinkInfo; 6],
    out: &mut [u8],
) -> NvStatus {
    encode_status_gv100_with_pci(local_gpu_id, 0x1db5_10de, links, &[0x1db5_10de; 6], out)
}

/// Encodes full `NV2080_CTRL_CMD_NVLINK_GET_NVLINK_STATUS` (`0x20803002`, 13344 bytes)
/// for GV100 NVLink 2.0 with enumerated local/remote PCI identities, stock active link
/// caps (`0x110a` with `VALID` set), `remoteDeviceInfo` at `+0x60`, and `localDeviceInfo`
/// at `+0x98` (matching 580.178.04 ABI and fixing `#165` dual-NV6 LCE4 selection).
pub fn encode_status_gv100_with_pci(
    local_gpu_id: u32,
    local_pci_dev_id: u32,
    links: &[NvlinkLiveLinkInfo; 6],
    remote_pci_dev_ids: &[u32; 6],
    out: &mut [u8],
) -> NvStatus {
    let st = encode_status(0x3f, out);
    if st != NvStatus::OK {
        return st;
    }
    let put32 = |buf: &mut [u8], off: usize, v: u32| {
        buf[off..off + 4].copy_from_slice(&v.to_le_bytes());
    };
    let put16 = |buf: &mut [u8], off: usize, v: u16| {
        buf[off..off + 2].copy_from_slice(&v.to_le_bytes());
    };
    let put64 = |buf: &mut [u8], off: usize, v: u64| {
        buf[off..off + 8].copy_from_slice(&v.to_le_bytes());
    };
    let local_domain = (local_gpu_id >> 16) & 0xffff;
    let local_bus = ((local_gpu_id >> 8) & 0xff) as u16;
    let local_dev = (local_gpu_id & 0xff) as u16;
    let loc_pci = if local_pci_dev_id != 0 {
        local_pci_dev_id
    } else {
        0x1db5_10de
    };

    for (idx, info) in links.iter().enumerate() {
        let base = 0x20 + idx * 0xd0;
        if base + 0xd0 > out.len() {
            break;
        }
        // +0x00 capsTbl: stock GV100 NVLink 2.0 active caps (`0x110a` with VALID set, #165).
        put32(
            out,
            base,
            if info.active {
                0x0000_110a
            } else {
                0x0000_0000
            },
        );
        out[base + 0x04] = 1; // phyType = NVHS
        out[base + 0x05] = 8; // subLinkWidth = 8 lanes (NVLink 2.0)
                              // +0x08 linkState: 3 = ACTIVE, 0 = INIT
        put32(out, base + 0x08, if info.active { 3 } else { 0 });
        // +0x0c rxSublinkStatus, +0x0d txSublinkStatus: 0 = HS, 3 = OFF
        out[base + 0x0c] = if info.active { 0 } else { 3 };
        out[base + 0x0d] = if info.active { 0 } else { 3 };
        out[base + 0x0e] = 0; // bLaneReversal
        out[base + 0x0f] = 2; // nvlinkVersion = 2.0
        out[base + 0x10] = 2; // nciVersion = 2.0
        out[base + 0x11] = 2; // phyVersion = 2.0
        if info.active {
            // GV100 NVLink 2.0: 25.781 GB/s line rate, 25.000 GB/s data rate.
            put32(out, base + 0x14, 25_781_000); // nvlinkLinkClockKHz
            put32(out, base + 0x18, 156_250); // nvlinkCommonClockSpeedKHz
            put32(out, base + 0x1c, 156_250); // nvlinkRefClkSpeedKHz
            put32(out, base + 0x20, 156); // nvlinkCommonClockSpeedMhz
            put32(out, base + 0x24, 25_781); // nvlinkLineRateMbps
            put32(out, base + 0x28, 25_781); // nvlinkLinkClockMhz
            out[base + 0x2c] = 1; // nvlinkRefClkType = NVHS
            put32(out, base + 0x30, 25_000_000); // nvlinkLinkDataRateKiBps
            put32(out, base + 0x34, 156); // nvlinkRefClkSpeedMhz
            out[base + 0x38] = 1; // connected
            out[base + 0x39] = 0; // loopProperty = NONE
            out[base + 0x3a] = info.remote_link;
            out[base + 0x3b] = idx as u8;

            // remoteDeviceInfo at +0x60 (NV2080_CTRL_NVLINK_DEVICE_INFO, 0x38 bytes):
            //   +0x00 deviceIdFlags (1 = PCI), +0x04 domain, +0x08 bus, +0x0a device,
            //   +0x0c function, +0x10 pciDeviceId, +0x18 deviceType (2 = GPU)
            let rem_base = base + 0x60;
            let rem_domain = (info.remote_gpu_id >> 16) & 0xffff;
            let rem_bus = ((info.remote_gpu_id >> 8) & 0xff) as u16;
            let rem_dev = (info.remote_gpu_id & 0xff) as u16;
            let rem_pci = if remote_pci_dev_ids[idx] != 0 {
                remote_pci_dev_ids[idx]
            } else {
                loc_pci
            };
            put32(out, rem_base, 1); // FLAGS_PCI
            put32(out, rem_base + 0x04, rem_domain);
            put16(out, rem_base + 0x08, rem_bus);
            put16(out, rem_base + 0x0a, rem_dev);
            put16(out, rem_base + 0x0c, 0);
            put32(out, rem_base + 0x10, rem_pci);
            put64(out, rem_base + 0x18, 2); // DEVICE_TYPE_GPU
        } else {
            out[base + 0x38] = 0;
            out[base + 0x3b] = idx as u8;
            put64(out, base + 0x60 + 0x18, 0xff); // DEVICE_TYPE_NONE
        }
        // localDeviceInfo at +0x98 (0x60 + 0x38 = 0x98, matching 580.178.04 ABI):
        let loc_base = base + 0x98;
        put32(out, loc_base, 1); // FLAGS_PCI
        put32(out, loc_base + 0x04, local_domain);
        put16(out, loc_base + 0x08, local_bus);
        put16(out, loc_base + 0x0a, local_dev);
        put16(out, loc_base + 0x0c, 0);
        put32(out, loc_base + 0x10, loc_pci);
        put64(out, loc_base + 0x18, 2); // DEVICE_TYPE_GPU
    }
    NvStatus::OK
}

/// Per-link stride (`0x108` bytes = `0x42` dwords) in `NV2080_CTRL_CMD_NVLINK_GET_ERR_INFO`
/// (`0x20803003`, `_nv057754rm`).
pub const ERR_INFO_LINK_STRIDE: usize = 0x108;

/// Unpacks the 4-bit per-link error flag word returned by `_nv047337rm` into the 4 consecutive
/// boolean bytes at `params + 0x20 + link * 0x108` matching `_nv057754rm` (`0x20803003`).
pub const fn unpack_err_info_flags(err_flags: u32) -> [u8; 4] {
    [
        (err_flags & 1) as u8,
        ((err_flags >> 1) & 1) as u8,
        ((err_flags >> 2) & 1) as u8,
        ((err_flags >> 3) & 1) as u8,
    ]
}

/// NVSwitch ASIC generation and SHARP (Scalable Hierarchical Aggregation and Reduction Protocol)
/// hardware capability profile across Volta–Blackwell fabric fabrics.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum NvswitchGeneration {
    None = 0,
    /// SV10 / Willow (NVLink 2.0, 18 ports, 25 GB/s uni per port, no SHARP).
    WillowSv10 = 1,
    /// LR10 / LimeRock (NVLink 3.0, 36 ports, 25 GB/s uni per port, no SHARP).
    LimeRockLr10 = 2,
    /// LS10 / Laguna (NVLink 4.0, 64 ports, 25 GB/s uni per port, SHARP v3).
    LagunaLs10 = 3,
    /// NVSwitch4 / Blackwell (NVLink 5.0, 72 ports, 50 GB/s uni per port, SHARP v4).
    BlackwellNvswitch4 = 4,
}

/// Hardware capabilities of an NVSwitch generation, including SHARP in-network reductions
/// and multicast FLA routing capacity.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NvswitchCapabilities {
    pub generation: NvswitchGeneration,
    pub nvlink_version: NvlinkVersion,
    pub port_count: u8,
    pub per_port_uni_mbps: u32,
    pub sharp_version: u8,
    pub max_multicast_groups: u16,
    pub supports_fla_routing: bool,
    pub supports_multicast_fla: bool,
}

impl NvswitchCapabilities {
    pub const fn for_generation(generation: NvswitchGeneration) -> Self {
        match generation {
            NvswitchGeneration::None => Self {
                generation,
                nvlink_version: NvlinkVersion::None,
                port_count: 0,
                per_port_uni_mbps: 0,
                sharp_version: 0,
                max_multicast_groups: 0,
                supports_fla_routing: false,
                supports_multicast_fla: false,
            },
            NvswitchGeneration::WillowSv10 => Self {
                generation,
                nvlink_version: NvlinkVersion::V2_0,
                port_count: 18,
                per_port_uni_mbps: 25_000,
                sharp_version: 0,
                max_multicast_groups: 0,
                supports_fla_routing: true,
                supports_multicast_fla: false,
            },
            NvswitchGeneration::LimeRockLr10 => Self {
                generation,
                nvlink_version: NvlinkVersion::V3_0,
                port_count: 36,
                per_port_uni_mbps: 25_000,
                sharp_version: 0,
                max_multicast_groups: 0,
                supports_fla_routing: true,
                supports_multicast_fla: false,
            },
            NvswitchGeneration::LagunaLs10 => Self {
                generation,
                nvlink_version: NvlinkVersion::V4_0,
                port_count: 64,
                per_port_uni_mbps: 25_000,
                sharp_version: 3,
                max_multicast_groups: 1024,
                supports_fla_routing: true,
                supports_multicast_fla: true,
            },
            NvswitchGeneration::BlackwellNvswitch4 => Self {
                generation,
                nvlink_version: NvlinkVersion::V5_0,
                port_count: 72,
                per_port_uni_mbps: 50_000,
                sharp_version: 4,
                max_multicast_groups: 2048,
                supports_fla_routing: true,
                supports_multicast_fla: true,
            },
        }
    }

    pub const fn for_gpu_family(family: ArchFamily) -> Self {
        match family {
            ArchFamily::Volta | ArchFamily::Turing => {
                Self::for_generation(NvswitchGeneration::WillowSv10)
            }
            ArchFamily::Ampere => Self::for_generation(NvswitchGeneration::LimeRockLr10),
            ArchFamily::Hopper => Self::for_generation(NvswitchGeneration::LagunaLs10),
            ArchFamily::Blackwell1 | ArchFamily::Blackwell2 | ArchFamily::Rubin => {
                Self::for_generation(NvswitchGeneration::BlackwellNvswitch4)
            }
            _ => Self::for_generation(NvswitchGeneration::None),
        }
    }

    /// Aggregate bidirectional switching bandwidth in MB/s (`port_count * per_port_uni_mbps * 2`).
    pub const fn total_bidi_bandwidth_mbps(&self) -> u32 {
        (self.port_count as u32)
            .saturating_mul(self.per_port_uni_mbps)
            .saturating_mul(2)
    }
}

/// NVLink 5.0 (Blackwell GB100/GB200) per-GPU link & SHARP v4 fabric descriptor.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Nvlink5Capabilities {
    pub active_links: u8,
    pub per_link_uni_mbps: u32,
    pub sharp_v4_enabled: bool,
    pub multicast_fla_enabled: bool,
    pub caps_tbl: u32,
}

impl Nvlink5Capabilities {
    pub const MAX_LINKS: u8 = 18;
    pub const PER_LINK_UNI_MBPS: u32 = 50_000;

    pub const fn new(
        active_links: u8,
        sharp_v4_enabled: bool,
        multicast_fla_enabled: bool,
    ) -> Self {
        let clamped = if active_links > Self::MAX_LINKS {
            Self::MAX_LINKS
        } else {
            active_links
        };
        Self {
            active_links: clamped,
            per_link_uni_mbps: Self::PER_LINK_UNI_MBPS,
            sharp_v4_enabled,
            multicast_fla_enabled,
            caps_tbl: NvlinkProfile::caps_tbl_for_version(NvlinkVersion::V5_0, clamped > 0),
        }
    }

    pub const fn aggregate_uni_mbps(&self) -> u32 {
        (self.active_links as u32).saturating_mul(self.per_link_uni_mbps)
    }

    pub const fn aggregate_bidi_mbps(&self) -> u32 {
        self.aggregate_uni_mbps().saturating_mul(2)
    }
}

/// Endpoint kind attached to an NVSwitch physical port.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum SwitchPortPeerKind {
    Disconnected = 0,
    Gpu = 1,
    NvSwitch = 2,
    Trunk = 3,
}

/// Per-port topology descriptor for an NVSwitch ingress/egress NPORT.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NvswitchPortDescriptor {
    pub port_id: u8,
    pub peer_kind: SwitchPortPeerKind,
    pub peer_node_id: u16,
    pub peer_device_id: u16,
    pub peer_port_id: u8,
    pub link_active: bool,
    pub line_rate_mbps: u32,
}

impl NvswitchPortDescriptor {
    pub const fn empty(port_id: u8) -> Self {
        Self {
            port_id,
            peer_kind: SwitchPortPeerKind::Disconnected,
            peer_node_id: 0,
            peer_device_id: 0,
            peer_port_id: 0,
            link_active: false,
            line_rate_mbps: 0,
        }
    }
}

/// FLA (Fabric Linear Address) ingress routing entry mapping a target FLA range
/// to an egress port mask on an NVSwitch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NvswitchFlaRoute {
    pub valid: bool,
    pub fla_base: u64,
    pub fla_size: u64,
    pub target_node_id: u16,
    pub target_gpu_id: u16,
    pub egress_port_mask: u64,
}

impl NvswitchFlaRoute {
    pub const fn empty() -> Self {
        Self {
            valid: false,
            fla_base: 0,
            fla_size: 0,
            target_node_id: 0,
            target_gpu_id: 0,
            egress_port_mask: 0,
        }
    }

    pub const fn contains(&self, fla_addr: u64) -> bool {
        if !self.valid || self.fla_size == 0 {
            return false;
        }
        match self.fla_base.checked_add(self.fla_size) {
            Some(end) => fla_addr >= self.fla_base && fla_addr < end,
            None => false,
        }
    }
}

/// SHARP multicast reduction group entry bound to a multicast FLA offset slot.
///
/// Mirrors the NVSwitch multicast FLA offset table (`NV_ERR_MC_FLA_OFFSET_TABLE_FULL` when full).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SharpMulticastGroup {
    pub active: bool,
    pub group_id: u16,
    pub mc_fla_base: u64,
    pub mc_fla_size: u64,
    pub member_port_mask: u64,
    pub sharp_reduction_ops: u32,
}

impl SharpMulticastGroup {
    pub const fn empty() -> Self {
        Self {
            active: false,
            group_id: 0,
            mc_fla_base: 0,
            mc_fla_size: 0,
            member_port_mask: 0,
            sharp_reduction_ops: 0,
        }
    }
}

/// Compact `#![no_std]` NVSwitch routing & SHARP multicast table (stack-safe).
pub const MAX_SWITCH_ROUTES: usize = 16;
pub const MAX_SHARP_GROUPS: usize = 16;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NvswitchRoutingTable {
    pub caps: NvswitchCapabilities,
    pub routes: [NvswitchFlaRoute; MAX_SWITCH_ROUTES],
    pub sharp_groups: [SharpMulticastGroup; MAX_SHARP_GROUPS],
}

impl NvswitchRoutingTable {
    pub const fn new(generation: NvswitchGeneration) -> Self {
        Self {
            caps: NvswitchCapabilities::for_generation(generation),
            routes: [NvswitchFlaRoute::empty(); MAX_SWITCH_ROUTES],
            sharp_groups: [SharpMulticastGroup::empty(); MAX_SHARP_GROUPS],
        }
    }

    pub fn install_fla_route(&mut self, route: NvswitchFlaRoute) -> NvStatus {
        if !self.caps.supports_fla_routing {
            return NvStatus(0x56); // NV_ERR_NOT_SUPPORTED
        }
        if !route.valid
            || route.fla_size == 0
            || route.egress_port_mask == 0
            || route.fla_base.checked_add(route.fla_size).is_none()
        {
            return NvStatus(0x1f); // NV_ERR_INVALID_ARGUMENT
        }
        for slot in self.routes.iter_mut() {
            if !slot.valid {
                *slot = route;
                return NvStatus::OK;
            }
        }
        NvStatus(0x1a) // NV_ERR_INSUFFICIENT_RESOURCES
    }

    pub fn lookup_fla_egress_mask(&self, fla_addr: u64) -> Option<u64> {
        for slot in self.routes.iter() {
            if slot.contains(fla_addr) {
                return Some(slot.egress_port_mask);
            }
        }
        None
    }

    pub fn alloc_sharp_group(
        &mut self,
        mc_fla_base: u64,
        mc_fla_size: u64,
        member_port_mask: u64,
        sharp_reduction_ops: u32,
    ) -> Result<u16, NvStatus> {
        if !self.caps.supports_multicast_fla || self.caps.sharp_version == 0 {
            return Err(NvStatus(0x56)); // NV_ERR_NOT_SUPPORTED
        }
        if mc_fla_size == 0
            || member_port_mask == 0
            || mc_fla_base.checked_add(mc_fla_size).is_none()
        {
            return Err(NvStatus(0x1f)); // NV_ERR_INVALID_ARGUMENT
        }
        for (idx, slot) in self.sharp_groups.iter_mut().enumerate() {
            if !slot.active {
                let group_id = idx as u16;
                *slot = SharpMulticastGroup {
                    active: true,
                    group_id,
                    mc_fla_base,
                    mc_fla_size,
                    member_port_mask,
                    sharp_reduction_ops,
                };
                return Ok(group_id);
            }
        }
        Err(NvStatus(0x1a)) // NV_ERR_INSUFFICIENT_RESOURCES (table full)
    }

    pub fn free_sharp_group(&mut self, group_id: u16) -> NvStatus {
        let idx = group_id as usize;
        if idx >= MAX_SHARP_GROUPS || !self.sharp_groups[idx].active {
            return NvStatus(0x57); // NV_ERR_OBJECT_NOT_FOUND
        }
        self.sharp_groups[idx] = SharpMulticastGroup::empty();
        NvStatus::OK
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn protocol_metadata_accepts_explicit_topology_but_does_not_enable_links() {
        use NvlinkVersion as V;
        let profile = NvlinkProfile::for_protocol(V::V3_1, 3, false).unwrap();
        assert_eq!(profile.max_links, 3);
        assert_eq!(profile.version, V::V3_1);
        assert_eq!(profile.caps_tbl, 0x051f);
        assert_eq!(
            NvlinkProfile::for_protocol(V::None, 0, false)
                .unwrap()
                .caps_tbl,
            0
        );
        assert!(NvlinkProfile::for_protocol(V::None, 0, true).is_none());
        assert!(NvlinkProfile::for_protocol(V::None, 1, false).is_none());
        assert!(NvlinkProfile::for_protocol(V::V5_0, 0, false).is_none());
        assert!(NvlinkProfile::for_protocol(V::V5_0, 64, true).is_none());
        let mut out = [0; CAPS_PARAMS_BYTES];
        assert_eq!(encode_caps(profile, 0, 0, &mut out), NvStatus::OK);
        assert_eq!(&out[8..], &[0; CAPS_PARAMS_BYTES - 8]);
    }

    #[test]
    fn gv100_nvlink_caps_matches_stock_sxm2_words() {
        let mut buf = [0xa5u8; CAPS_PARAMS_BYTES];
        let st = encode_caps(
            NvlinkProfile::for_family(ArchFamily::Volta),
            0x3f,
            0x3f,
            &mut buf,
        );
        assert_eq!(st, NvStatus::OK);
        let words: [u32; 12] =
            core::array::from_fn(|i| u32::from_le_bytes(buf[4 * i..4 * i + 4].try_into().unwrap()));
        assert_eq!(
            words,
            [
                0x111f,
                0x0202_0202,
                0x3f,
                0x3f,
                0x1,
                0x0,
                0x3f,
                0x0,
                0x1,
                0x0,
                0x3f,
                0x0,
            ]
        );
    }

    #[test]
    fn multi_arch_nvlink_profiles_cover_pascal_through_blackwell() {
        assert_eq!(NvlinkProfile::for_family(ArchFamily::Maxwell2).max_links, 0);
        assert_eq!(NvlinkProfile::for_family(ArchFamily::Pascal).max_links, 4);
        assert_eq!(
            NvlinkProfile::for_family(ArchFamily::Pascal).caps_tbl,
            0x110f
        );
        assert_eq!(NvlinkProfile::for_family(ArchFamily::Volta).max_links, 6);
        assert_eq!(
            NvlinkProfile::for_family(ArchFamily::Volta).caps_tbl,
            0x111f
        );
        assert_eq!(NvlinkProfile::for_family(ArchFamily::Ampere).max_links, 12);
        assert_eq!(
            NvlinkProfile::for_family(ArchFamily::Ampere).caps_tbl,
            0x151f
        );
        assert_eq!(NvlinkProfile::for_family(ArchFamily::Hopper).max_links, 18);
        assert_eq!(
            NvlinkProfile::for_family(ArchFamily::Hopper).caps_tbl,
            0x151f
        );
        assert_eq!(
            NvlinkProfile::for_family(ArchFamily::Blackwell1).version,
            NvlinkVersion::V5_0
        );
        assert_eq!(
            NvlinkProfile::for_family(ArchFamily::Blackwell1).caps_tbl,
            0x131f
        );
        assert_eq!(unpack_err_info_flags(0b0000), [0, 0, 0, 0]);
        assert_eq!(unpack_err_info_flags(0b1011), [1, 1, 0, 1]);
        assert_eq!(unpack_err_info_flags(0xffff_fff5), [1, 0, 1, 0]);
        let mut status_buf = [0xffu8; 24];
        assert_eq!(encode_status(0, &mut status_buf), NvStatus::OK);
        assert_eq!(status_buf, [0u8; 24]);
    }

    #[test]
    fn nvlink5_sharp_and_nvswitch_routing_table() {
        let nv5 = Nvlink5Capabilities::new(18, true, true);
        assert_eq!(nv5.caps_tbl, 0x131f);
        assert_eq!(nv5.aggregate_uni_mbps(), 900_000);
        assert_eq!(nv5.aggregate_bidi_mbps(), 1_800_000);

        let bw_sw = NvswitchCapabilities::for_gpu_family(ArchFamily::Blackwell1);
        assert_eq!(bw_sw.generation, NvswitchGeneration::BlackwellNvswitch4);
        assert_eq!(bw_sw.port_count, 72);
        assert_eq!(bw_sw.sharp_version, 4);
        assert_eq!(bw_sw.total_bidi_bandwidth_mbps(), 7_200_000);

        let mut rt = NvswitchRoutingTable::new(NvswitchGeneration::BlackwellNvswitch4);
        assert_eq!(
            rt.install_fla_route(NvswitchFlaRoute {
                valid: true,
                fla_base: 0x0001_0000_0000,
                fla_size: 0x0000_4000_0000,
                target_node_id: 2,
                target_gpu_id: 3,
                egress_port_mask: 0x00ff,
            }),
            NvStatus::OK
        );
        assert_eq!(rt.lookup_fla_egress_mask(0x0001_1000_0000), Some(0x00ff));
        assert_eq!(rt.lookup_fla_egress_mask(0x0002_0000_0000), None);

        let gid = rt
            .alloc_sharp_group(0x0040_0000_0000, 0x2000_0000, 0x000f, 0x7)
            .unwrap();
        assert_eq!(gid, 0);
        assert_eq!(rt.free_sharp_group(gid), NvStatus::OK);
        assert_eq!(rt.free_sharp_group(gid), NvStatus(0x57));

        let mut willow = NvswitchRoutingTable::new(NvswitchGeneration::WillowSv10);
        assert_eq!(
            willow.alloc_sharp_group(0x1000, 0x1000, 1, 1),
            Err(NvStatus(0x56))
        );

        // Overflowing FLA / MC-FLA ranges are rejected with INVALID_ARGUMENT (0x1f).
        assert_eq!(
            rt.install_fla_route(NvswitchFlaRoute {
                valid: true,
                fla_base: u64::MAX - 0x100,
                fla_size: 0x1000,
                target_node_id: 1,
                target_gpu_id: 1,
                egress_port_mask: 1,
            }),
            NvStatus(0x1f)
        );
        assert_eq!(
            rt.alloc_sharp_group(u64::MAX - 0x100, 0x1000, 1, 1),
            Err(NvStatus(0x1f))
        );
    }
}
