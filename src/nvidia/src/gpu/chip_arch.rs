//! Multi-architecture GPU chip identity and HAL profile table for NVIDIA 580.178.04.
//!
//! Bit-exact decoding of `PMC_BOOT_0` (`0x0`) and `PMC_BOOT_42` (`0xa00`) follows
//! `_nv030823rm` (`nv-kernel.o_binary` 580.178.04). Class IDs follow `_nv041172rm`
//! (`gr_golden::method_class_kind`), and GSP-RM firmware defaults follow `_nv031458rm`
//! (`hardware::firmware_capability`).
use crate::hardware;

/// Decoded `PMC_BOOT_0` + `PMC_BOOT_42` fields matching `_nv030823rm` (`GPU+0xd00..0xd34`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BootId {
    /// `GPU+0xd00` / `GPU+0xd28`: `(boot42 >> 20) & 0x3f0` (e.g. `0x140` for GV100).
    pub architecture: u32,
    /// `GPU+0xd04` / `GPU+0xd24`: `(boot42 >> 20) & 0xf` (e.g. `0x0` for GV100).
    pub implementation: u32,
    /// `GPU+0xd0c`: `(boot42 >> 20) & 0x3ff`.
    pub chip_id: u32,
    /// `GPU+0xd2c`: `(boot42 >> 16) & 0xf` (major revision).
    pub major_rev: u32,
    /// `GPU+0xd30`: `(boot42 >> 12) & 0xf` (minor revision).
    pub minor_rev: u32,
    /// `GPU+0xd34`: `(boot42 >> 8) & 0xf` (minor extended revision).
    pub minor_ext_rev: u32,
    /// `GPU+0xd14`: legacy `PMC_BOOT_0` architecture (`((boot0 >> 3 & 0x20) | (boot0 >> 24 & 0x1f)) << 4`).
    pub boot0_arch: u32,
    /// `GPU+0xd10`: legacy `PMC_BOOT_0` implementation (`(boot0 >> 20) & 0xf`).
    pub boot0_impl: u32,
    /// `GPU+0xd18`: legacy `PMC_BOOT_0` major revision (`(boot0 >> 4) & 0xf`).
    pub boot0_major: u32,
    /// `GPU+0xd1c`: legacy `PMC_BOOT_0` minor revision (`boot0 & 0xf`).
    pub boot0_minor: u32,
}

impl BootId {
    /// Exact `_nv030823rm` decode of `(PMC_BOOT_0, PMC_BOOT_42)`.
    pub const fn decode(boot0: u32, boot42: u32) -> Self {
        let arch_impl_42 = boot42 >> 20;
        Self {
            architecture: arch_impl_42 & 0x3f0,
            implementation: arch_impl_42 & 0xf,
            chip_id: arch_impl_42 & 0x3ff,
            major_rev: (boot42 >> 16) & 0xf,
            minor_rev: (boot42 >> 12) & 0xf,
            minor_ext_rev: (boot42 >> 8) & 0xf,
            boot0_arch: (((boot0 >> 3) & 0x20) | ((boot0 >> 24) & 0x1f)) << 4,
            boot0_impl: (boot0 >> 20) & 0xf,
            boot0_major: (boot0 >> 4) & 0xf,
            boot0_minor: boot0 & 0xf,
        }
    }

    /// Alias of [`Self::decode`] matching `(PMC_BOOT_0, PMC_BOOT_42)` register inputs.
    pub const fn from_pmc_boot(pmc_boot_0: u32, pmc_boot_42: u32) -> Self {
        Self::decode(pmc_boot_0, pmc_boot_42)
    }

    /// 6-bit `PMC_BOOT_42` architecture number (`(boot42 >> 24) & 0x3f`, e.g. `0x14` for Volta).
    pub const fn boot42_arch(&self) -> u32 {
        self.architecture >> 4
    }

    /// Resolves the [`ArchFamily`] directly from this decoded `BootId`.
    pub const fn arch_family(&self) -> Option<ArchFamily> {
        ArchFamily::from_boot42_arch(self.boot42_arch())
    }

    /// Resolves the static [`ChipProfile`] for this decoded `BootId`.
    pub fn profile(&self) -> Option<ChipProfile> {
        profile_for(self.boot42_arch(), self.implementation)
    }
}

/// GPU architecture families supported by `nvdriver` (Maxwell–Blackwell + 620.70.06 Rubin).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ArchFamily {
    Maxwell1,
    Maxwell2,
    Pascal,
    Volta,
    Turing,
    Ampere,
    Hopper,
    Ada,
    Blackwell1,
    Blackwell2,
    /// Rubin (`GR100`, `NV_PMC_BOOT_42_ARCHITECTURE_GR100 = 0x1c`, 620.70.06).
    Rubin,
}

impl ArchFamily {
    /// Maps the 6-bit `PMC_BOOT_42` architecture field (`0x11..=0x1c`) to its family.
    pub const fn from_boot42_arch(arch: u32) -> Option<Self> {
        match arch {
            0x11 => Some(Self::Maxwell1),
            0x12 => Some(Self::Maxwell2),
            0x13 => Some(Self::Pascal),
            0x14 | 0x15 => Some(Self::Volta),
            0x16 => Some(Self::Turing),
            0x17 => Some(Self::Ampere),
            0x18 => Some(Self::Hopper),
            0x19 => Some(Self::Ada),
            0x1a => Some(Self::Blackwell1),
            0x1b => Some(Self::Blackwell2),
            0x1c => Some(Self::Rubin),
            _ => None,
        }
    }

    /// GMMU page-table format version for this architecture family.
    pub const fn mmu_format(self) -> MmuFormat {
        match self {
            Self::Maxwell1 | Self::Maxwell2 => MmuFormat::Ver1,
            Self::Pascal | Self::Volta | Self::Turing | Self::Ampere | Self::Ada => MmuFormat::Ver2,
            Self::Hopper | Self::Blackwell1 | Self::Blackwell2 | Self::Rubin => MmuFormat::Ver3,
        }
    }

    /// Returns `true` for pre-GSP architectures (Maxwell, Pascal, Volta).
    pub const fn is_pre_gsp(self) -> bool {
        matches!(
            self,
            Self::Maxwell1 | Self::Maxwell2 | Self::Pascal | Self::Volta
        )
    }

    /// Returns `true` for GSP-RM architectures (Turing, Ampere, Ada, Hopper, Blackwell).
    pub const fn uses_gsp_rm(self) -> bool {
        !self.is_pre_gsp()
    }
}

/// GPU MMU page-table format version.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MmuFormat {
    /// Maxwell (2-level PDE/PTE).
    Ver1,
    /// Pascal / Volta / Turing / Ampere / Ada (5-level 49-bit VA).
    Ver2,
    /// Hopper / Blackwell (5-level 57-bit VA, 512 MiB pages).
    Ver3,
}

/// Static HAL profile for a discrete GPU chip in NVIDIA 580.178.04.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ChipProfile {
    pub family: ArchFamily,
    pub boot42_arch: u8,
    pub boot42_impl: u8,
    pub mmu_format: MmuFormat,
    /// Primary Compute class ID (verified against `_nv041172rm`).
    pub compute_class: u16,
    /// Primary 3D class ID (verified against `_nv041172rm`).
    pub three_d_class: u16,
    /// Primary GPFIFO channel class ID (verified against `_nv000100rm`).
    pub channel_class: u16,
    /// Primary DMA Copy Engine class ID (verified against `_nv039713rm`).
    pub copy_engine_class: u16,
    /// Primary Usermode doorbell class ID (verified against `_nv046795rm` / `.rodata` class tables).
    pub usermode_class: Option<u16>,
    /// Shipped 580.178.04 GSP-RM ELF firmware filename (`gsp_tu10x.bin` or `gsp_ga10x.bin`), when supported.
    pub gsp_firmware: Option<&'static str>,
    /// GSP-RM capability from `_nv031458rm` (`hardware::firmware_capability`).
    pub gsp_supported: bool,
    pub gsp_default: bool,
}

/// Exact `_nv000100rm` GPFIFO channel class recognition for NVIDIA 580.178.04.
pub const fn is_gpfifo_class(class_id: u16) -> bool {
    matches!(
        class_id,
        0x906f
            | 0xa06f
            | 0xa16f
            | 0xb06f
            | 0xc06f
            | 0xc36f
            | 0xc46f
            | 0xc56f
            | 0xc86f
            | 0xc96f
            | 0xca6f
    )
}

/// Exact `_nv039713rm` DMA Copy Engine class recognition for NVIDIA 580.178.04.
pub const fn is_copy_engine_class(class_id: u16) -> bool {
    matches!(
        class_id,
        0xb0b5 | 0xc0b5 | 0xc1b5 | 0xc3b5 | 0xc5b5 | 0xc6b5 | 0xc7b5 | 0xc8b5 | 0xc9b5 | 0xcab5
    )
}

/// Canonical `(compute_class, three_d_class, channel_class, copy_engine_class)` tuple
/// for any discrete `(ArchFamily, boot42_impl)` pair. Shared by `profile_for()` and
/// `rmapi::providers::class_db::map_class_for_arch()` so architecture class tables stay in sync.
pub const fn arch_classes(family: ArchFamily, boot42_impl: u32) -> (u16, u16, u16, u16) {
    match (family, boot42_impl) {
        // GM10x channels are KEPLER_CHANNEL_GPFIFO_B (0xa16f), the class stock 580 lists and
        // allocates on GM107 (seen on the Tesla M10); GM20x uses MAXWELL_CHANNEL_GPFIFO_A.
        (ArchFamily::Maxwell1, _) => (0xb0c0, 0xb097, 0xa16f, 0xb0b5),
        (ArchFamily::Maxwell2, _) => (0xb1c0, 0xb197, 0xb06f, 0xb0b5),
        (ArchFamily::Pascal, 0) => (0xc0c0, 0xc097, 0xc06f, 0xc0b5),
        (ArchFamily::Pascal, _) => (0xc1c0, 0xc197, 0xc06f, 0xc1b5),
        (ArchFamily::Volta, _) => (0xc3c0, 0xc397, 0xc36f, 0xc3b5),
        (ArchFamily::Turing, _) => (0xc5c0, 0xc597, 0xc46f, 0xc5b5),
        (ArchFamily::Ampere, 0) => (0xc6c0, 0xc697, 0xc56f, 0xc6b5),
        (ArchFamily::Ampere, _) => (0xc7c0, 0xc797, 0xc56f, 0xc7b5),
        (ArchFamily::Ada, _) => (0xc9c0, 0xc997, 0xc56f, 0xc7b5),
        (ArchFamily::Hopper, _) => (0xcbc0, 0xcb97, 0xc86f, 0xc8b5),
        (ArchFamily::Blackwell1, _) => (0xcdc0, 0xcd97, 0xc96f, 0xc9b5),
        (ArchFamily::Blackwell2, _) => (0xcec0, 0xce97, 0xca6f, 0xcab5),
        (ArchFamily::Rubin, _) => (0xcfc0, 0xcf97, 0xcb6f, 0xcbb5),
    }
}

/// Resolves the static HAL profile for any discrete `(boot42_arch, boot42_impl)` pair
/// supported by NVIDIA 580.178.04.
pub fn profile_for(boot42_arch: u32, boot42_impl: u32) -> Option<ChipProfile> {
    let family = ArchFamily::from_boot42_arch(boot42_arch)?;
    let (compute_class, three_d_class, channel_class, copy_engine_class) =
        arch_classes(family, boot42_impl);
    let usermode_class = match family {
        ArchFamily::Maxwell1 | ArchFamily::Maxwell2 | ArchFamily::Pascal => None,
        ArchFamily::Volta => Some(0xc361),
        ArchFamily::Turing | ArchFamily::Ampere | ArchFamily::Ada => Some(0xc461),
        ArchFamily::Hopper | ArchFamily::Blackwell1 => Some(0xc661),
        ArchFamily::Blackwell2 | ArchFamily::Rubin => Some(0xc761),
    };
    let boot42 = ((boot42_arch & 0x3f) << 24) | ((boot42_impl & 0xf) << 20);
    let cap = hardware::firmware_capability(boot42, false, false);
    let gsp_firmware = if !cap.supported {
        None
    } else if family == ArchFamily::Turing || (family == ArchFamily::Ampere && boot42_impl == 0) {
        Some("gsp_tu10x.bin")
    } else {
        Some("gsp_ga10x.bin")
    };
    Some(ChipProfile {
        family,
        boot42_arch: boot42_arch as u8,
        boot42_impl: boot42_impl as u8,
        mmu_format: family.mmu_format(),
        compute_class,
        three_d_class,
        channel_class,
        copy_engine_class,
        usermode_class,
        gsp_firmware,
        gsp_supported: cap.supported,
        gsp_default: cap.default_enabled,
    })
}

/// Shared Tegra SoC identifiers supported in NVIDIA 580.178.04 (`hardware::soc_key`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TegraSocId {
    /// Tegra194 (Xavier, GV11B Volta iGPU, `soc_key = 0x194`).
    T194,
    /// Tegra234 (Orin, GA10B Ampere iGPU, `soc_key = 0x234`, alias `0x23a -> 0x234`).
    T234,
    /// Tegra264 (Thor, GB20B Blackwell2 iGPU, `soc_key = 0x264`).
    T264,
}

impl TegraSocId {
    /// Canonical `soc_key` value (`(hidrev_chip_id << 4) | minor_nib`) from `hardware::soc_key`.
    pub const fn soc_key(self) -> u32 {
        match self {
            Self::T194 => 0x194,
            Self::T234 => 0x234,
            Self::T264 => 0x264,
        }
    }

    /// Resolves a `TegraSocId` from a raw `PMC_BOOT_0` / HIDREV register using `hardware::soc_key`.
    pub fn from_boot0(boot0: u32) -> Option<Self> {
        Self::from_soc_key(hardware::soc_key(boot0))
    }

    /// Resolves a `TegraSocId` from an already-decoded `soc_key`.
    pub const fn from_soc_key(key: u32) -> Option<Self> {
        match key {
            0x194 => Some(Self::T194),
            0x234 => Some(Self::T234),
            0x264 => Some(Self::T264),
            _ => None,
        }
    }
}

/// Shared Tegra SoC architecture/boot-ID/MMU/display/GSP descriptor in NVIDIA 580.178.04.
///
/// Reflects `_nv031458rm` (`hardware::firmware_capability` with `soc_display`),
/// `hardware::soc_key` (`0x23a -> 0x234` Orin remap), `abi/mmu/blackwell_mmu.c`
/// integrated sysmem-only MMU mode, and `rm_init_tegra_dynamic_power_management`
/// railgating support.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TegraSocProfile {
    pub soc_id: TegraSocId,
    pub name: &'static str,
    pub soc_key: u32,
    pub hidrev_chip_id: u8,
    pub gpu_family: ArchFamily,
    pub boot42_arch: u8,
    pub boot42_impl: u8,
    pub mmu_format: MmuFormat,
    /// Integrated Tegra iGPUs have no dedicated vidmem and use sysmem apertures only.
    pub integrated_sysmem_only: bool,
    /// SoC display engine (nvdisplay / DCE) present alongside the iGPU.
    pub has_soc_display: bool,
    /// Tegra PCI/platform iGPU railgating support (`rm_init_tegra_dynamic_power_management`).
    pub supports_railgating: bool,
    pub compute_class: u16,
    pub three_d_class: u16,
    pub channel_class: u16,
    pub copy_engine_class: u16,
    pub usermode_class: u16,
    /// Whether the iGPU supports GSP-RM (`false` on pre-GSP Volta `T194`/`GV11B`,
    /// `arch=0x15`, which lacks GSP hardware; for Turing+ SoCs matches
    /// `_nv031458rm(boot42, soc_display=true, vgpu_host=false)`).
    pub gsp_supported: bool,
    /// Whether GSP-RM is enabled by default (always `false` on pre-GSP Volta `T194` and
    /// on Turing+ Tegra SoCs with `soc_display=true`, including `GB20B` `arch=0x1b, impl=0xb`).
    pub gsp_default: bool,
}

/// Static table of shared Tegra SoC descriptors (`T194` Xavier, `T234` Orin, `T264` Thor).
pub const TEGRA_SOC_PROFILES: [TegraSocProfile; 3] = [
    TegraSocProfile {
        soc_id: TegraSocId::T194,
        name: "Tegra194 (Xavier / GV11B)",
        soc_key: 0x194,
        hidrev_chip_id: 0x19,
        gpu_family: ArchFamily::Volta,
        boot42_arch: 0x15,
        boot42_impl: 0xb,
        mmu_format: MmuFormat::Ver2,
        integrated_sysmem_only: true,
        has_soc_display: true,
        supports_railgating: true,
        compute_class: 0xc3c0,
        three_d_class: 0xc397,
        channel_class: 0xc36f,
        copy_engine_class: 0xc3b5,
        usermode_class: 0xc361,
        gsp_supported: false,
        gsp_default: false,
    },
    TegraSocProfile {
        soc_id: TegraSocId::T234,
        name: "Tegra234 (Orin / GA10B)",
        soc_key: 0x234,
        hidrev_chip_id: 0x23,
        gpu_family: ArchFamily::Ampere,
        boot42_arch: 0x17,
        boot42_impl: 0xb,
        mmu_format: MmuFormat::Ver2,
        integrated_sysmem_only: true,
        has_soc_display: true,
        supports_railgating: true,
        compute_class: 0xc7c0,
        three_d_class: 0xc797,
        channel_class: 0xc56f,
        copy_engine_class: 0xc6b5,
        usermode_class: 0xc661,
        gsp_supported: true,
        gsp_default: false,
    },
    TegraSocProfile {
        soc_id: TegraSocId::T264,
        name: "Tegra264 (Thor / GB20B)",
        soc_key: 0x264,
        hidrev_chip_id: 0x26,
        gpu_family: ArchFamily::Blackwell2,
        boot42_arch: 0x1b,
        boot42_impl: 0xb,
        mmu_format: MmuFormat::Ver3,
        integrated_sysmem_only: true,
        has_soc_display: true,
        supports_railgating: true,
        compute_class: 0xcec0,
        three_d_class: 0xce97,
        channel_class: 0xca6f,
        copy_engine_class: 0xcab5,
        usermode_class: 0xc661,
        gsp_supported: true,
        gsp_default: false,
    },
];

/// Looks up the shared Tegra SoC descriptor for a [`TegraSocId`].
pub const fn tegra_soc_profile(soc_id: TegraSocId) -> &'static TegraSocProfile {
    match soc_id {
        TegraSocId::T194 => &TEGRA_SOC_PROFILES[0],
        TegraSocId::T234 => &TEGRA_SOC_PROFILES[1],
        TegraSocId::T264 => &TEGRA_SOC_PROFILES[2],
    }
}

/// Resolves a shared Tegra SoC descriptor directly from a raw `PMC_BOOT_0` / HIDREV register.
pub fn tegra_soc_profile_for_boot0(boot0: u32) -> Option<&'static TegraSocProfile> {
    TegraSocId::from_boot0(boot0).map(tegra_soc_profile)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu::gr_golden::method_class_kind;

    #[test]
    fn gv100_boot_decode_matches_nv030823rm() {
        let id = BootId::decode(0x1400_00a1, 0x1401_0000);
        assert_eq!(id.architecture, 0x140);
        assert_eq!(id.implementation, 0x0);
        assert_eq!(id.chip_id, 0x140);
        assert_eq!(id.major_rev, 0x1);
        assert_eq!(id.boot0_arch, 0x140);
        assert_eq!(id.boot0_major, 0xa);
        assert_eq!(id.boot0_minor, 0x1);
        assert_eq!(id.boot42_arch(), 0x14);
    }

    #[test]
    fn every_discrete_580_chip_tuple_has_verified_profile_and_classes() {
        let mut discrete_count = 0usize;
        for chip in &hardware::CHIPS {
            if chip.architecture == 0 || chip.soc != 0 {
                continue;
            }
            discrete_count += 1;
            let prof = profile_for(chip.architecture, chip.implementation)
                .expect("every 580.178.04 discrete chip must have a profile");
            assert_eq!(u32::from(prof.boot42_arch), chip.architecture);
            assert_eq!(u32::from(prof.boot42_impl), chip.implementation);
            // Cross-check against `_nv041172rm` (3 = Compute, 0 = 3D),
            // `_nv000100rm` (GPFIFO channel), and `_nv039713rm` (DMA Copy Engine).
            assert_eq!(method_class_kind(prof.compute_class), 3);
            assert_eq!(method_class_kind(prof.three_d_class), 0);
            assert!(is_gpfifo_class(prof.channel_class));
            assert!(is_copy_engine_class(prof.copy_engine_class));
            // Cross-check GSP capability against `_nv031458rm`.
            let boot42 = (chip.architecture << 24) | (chip.implementation << 20);
            let cap = hardware::firmware_capability(boot42, false, false);
            assert_eq!(prof.gsp_supported, cap.supported);
            assert_eq!(prof.gsp_default, cap.default_enabled);
            assert_eq!(prof.gsp_firmware.is_some(), cap.supported);
        }
        assert_eq!(discrete_count, 43);
        assert_eq!(profile_for(0x14, 0x0).unwrap().usermode_class, Some(0xc361));
        assert_eq!(
            profile_for(0x16, 0x2).unwrap().gsp_firmware,
            Some("gsp_tu10x.bin")
        );
        assert_eq!(
            profile_for(0x17, 0x0).unwrap().gsp_firmware,
            Some("gsp_tu10x.bin")
        );
        assert_eq!(
            profile_for(0x17, 0x2).unwrap().gsp_firmware,
            Some("gsp_ga10x.bin")
        );
        assert_eq!(
            profile_for(0x18, 0x0).unwrap().gsp_firmware,
            Some("gsp_ga10x.bin")
        );
        // GA100 uses AMPERE_DMA_COPY_A (0xc6b5); GA10x (including GA107 / RTX 3050 Mobile)
        // and AD10x use AMPERE_DMA_COPY_B (0xc7b5) and TURING_USERMODE_A (0xc461).
        let ga100 = profile_for(0x17, 0x0).unwrap();
        assert_eq!(ga100.copy_engine_class, 0xc6b5);
        assert_eq!(ga100.usermode_class, Some(0xc461));
        let ga107 = profile_for(0x17, 0x7).unwrap();
        assert_eq!(ga107.compute_class, 0xc7c0);
        assert_eq!(ga107.channel_class, 0xc56f);
        assert_eq!(ga107.copy_engine_class, 0xc7b5);
        assert_eq!(ga107.usermode_class, Some(0xc461));
        assert_eq!(ga107.gsp_firmware, Some("gsp_ga10x.bin"));
        let ad107 = profile_for(0x19, 0x7).unwrap();
        assert_eq!(ad107.copy_engine_class, 0xc7b5);
        assert_eq!(ad107.usermode_class, Some(0xc461));
        assert_eq!(profile_for(0x18, 0x0).unwrap().usermode_class, Some(0xc661));
    }

    #[test]
    fn blackwell_gb20b_disables_gsp_default_per_nv031458rm() {
        let gb202 = profile_for(0x1b, 0x2).unwrap();
        assert!(gb202.gsp_supported && gb202.gsp_default);
        assert_eq!(gb202.mmu_format, MmuFormat::Ver3);

        let gb20b = profile_for(0x1b, 0xb).unwrap();
        assert!(gb20b.gsp_supported && !gb20b.gsp_default);
    }

    #[test]
    fn gv11b_boot_decode_and_profile_match_xavier_hardware() {
        let id = BootId::decode(0x15b0_00a2, 0x15b0_00a2);
        assert_eq!(id.architecture, 0x150);
        assert_eq!(id.implementation, 0xb);
        assert_eq!(id.chip_id, 0x15b);
        assert_eq!(id.major_rev, 0x0);
        assert_eq!(id.minor_rev, 0x0);
        assert_eq!(id.minor_ext_rev, 0x0);
        assert_eq!(id.boot0_arch, 0x150);
        assert_eq!(id.boot0_impl, 0xb);
        assert_eq!(id.boot0_major, 0xa);
        assert_eq!(id.boot0_minor, 0x2);
        assert_eq!(id.boot42_arch(), 0x15);
        assert_eq!(id.arch_family(), Some(ArchFamily::Volta));

        let prof = profile_for(0x15, 0xb).expect("GV11B (0x15, 0xb) must resolve to Volta profile");
        assert_eq!(prof.family, ArchFamily::Volta);
        assert_eq!(prof.boot42_arch, 0x15);
        assert_eq!(prof.boot42_impl, 0xb);
        assert_eq!(prof.mmu_format, MmuFormat::Ver2);
        assert_eq!(prof.compute_class, 0xc3c0);
        assert_eq!(prof.three_d_class, 0xc397);
        assert_eq!(prof.channel_class, 0xc36f);
        assert_eq!(prof.copy_engine_class, 0xc3b5);
        assert_eq!(prof.usermode_class, Some(0xc361));
        assert_eq!(prof.gsp_firmware, None);
        assert!(!prof.gsp_supported);
        assert!(!prof.gsp_default);
        assert_eq!(id.profile(), Some(prof));
    }

    #[test]
    fn tegra_soc_descriptors_match_580_classes_and_gsp_policy() {
        for prof in &TEGRA_SOC_PROFILES {
            assert_eq!(method_class_kind(prof.compute_class), 3);
            assert_eq!(method_class_kind(prof.three_d_class), 0);
            assert!(is_gpfifo_class(prof.channel_class));
            assert!(is_copy_engine_class(prof.copy_engine_class));
            assert!(prof.integrated_sysmem_only);
            assert!(prof.has_soc_display);
            assert!(prof.supports_railgating);
            if prof.soc_id == TegraSocId::T194 {
                // T194 (GV11B, arch=0x15) is pre-GSP Volta: never supports GSP-RM.
                assert!(!prof.gsp_supported);
                assert!(!prof.gsp_default);
            } else {
                let boot42 =
                    (u32::from(prof.boot42_arch) << 24) | (u32::from(prof.boot42_impl) << 20);
                let cap = hardware::firmware_capability(boot42, prof.has_soc_display, false);
                assert_eq!(prof.gsp_supported, cap.supported);
                assert_eq!(prof.gsp_default, cap.default_enabled);
            }
        }
        // T194 (Xavier)
        let t194 = tegra_soc_profile_for_boot0(0x0000_1940).unwrap();
        assert_eq!(t194.soc_id, TegraSocId::T194);
        assert_eq!(t194.boot42_arch, 0x15);
        assert_eq!(t194.boot42_impl, 0xb);
        assert_eq!(t194.mmu_format, MmuFormat::Ver2);
        assert!(!t194.gsp_supported);
        assert!(!t194.gsp_default);
        // T234 (Orin) direct and 0x23a -> 0x234 alias from hardware::soc_key
        let t234 = tegra_soc_profile_for_boot0(0x0000_2340).unwrap();
        assert_eq!(t234.soc_id, TegraSocId::T234);
        let t234_alias = tegra_soc_profile_for_boot0(0x0000_23a0).unwrap();
        assert_eq!(t234_alias.soc_id, TegraSocId::T234);
        // T264 (Thor)
        let t264 = tegra_soc_profile_for_boot0(0x0000_2640).unwrap();
        assert_eq!(t264.soc_id, TegraSocId::T264);
        assert_eq!(t264.mmu_format, MmuFormat::Ver3);
        assert!(!t264.gsp_default);
        assert!(tegra_soc_profile_for_boot0(0x0000_0000).is_none());
    }
}
