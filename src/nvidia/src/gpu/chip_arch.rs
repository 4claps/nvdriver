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

/// GPU architecture families supported by `nvdriver` (Kepler–Blackwell + 620.70.06 Rubin).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ArchFamily {
    /// Kepler GK10x/GK11x (GTX 770, GTX 680, GTX 780 Ti).
    ///
    /// The 470.256.02 architecture constants are `0xe0` (GK100), `0xf0`
    /// (GK110), and `0x100` (GK200); the same values appear scaled by 16 in
    /// the legacy `PMC_BOOT_0` architecture field.
    Kepler,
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
    /// Maps the 6-bit `PMC_BOOT_42` architecture field to its family.
    ///
    /// The NVIDIA 470.256.02 driver's own architecture constants
    /// (`NV2080_CTRL_MC_ARCH_INFO_ARCHITECTURE_*` in
    /// `kernel/nvidia-uvm/ctrl2080mc.h`) are the same values scaled by 16,
    /// and its supported-chip table is 82 rows of
    /// `(architecture, implementation, soc)`.  Putting the two together:
    ///
    /// | family | `PMC_BOOT_42` arch | legacy `PMC_BOOT_0` arch | RM constant |
    /// |---|---|---|---|
    /// | GK100 (Kepler) | `0x0e` | `0x0e0` | `0xE0` |
    /// | GK110 (Kepler) | `0x0f` | `0x0f0` | `0xF0` |
    /// | GK200 (Kepler) | `0x10` | `0x100` | `0x100` |
    /// | GM000 (Maxwell1) | `0x11` | `0x110` | `0x110` |
    /// | GM200 (Maxwell2) | `0x12` | `0x120` | `0x120` |
    /// | GP100 (Pascal) | `0x13` | `0x130` | `0x130` |
    /// | GV100 (Volta) | `0x14` | `0x140` | `0x140` |
    /// | TU100 (Turing) | `0x16` | `0x160` | `0x160` |
    /// | GA100 (Ampere) | `0x17` | `0x170` | `0x170` |
    ///
    /// So Kepler occupies the three architecture values below Maxwell1, and the
    /// numbering for every family the 580 also supports is identical.
    pub const fn from_boot42_arch(arch: u32) -> Option<Self> {
        match arch {
            0x0e..=0x10 => Some(Self::Kepler),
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

    /// Maps the 9-bit legacy `PMC_BOOT_0` architecture field to its family.
    ///
    /// The legacy field carries the same family value as `PMC_BOOT_42`, scaled
    /// by 16, so Kepler spans `0x0e0..=0x10f` here and `0x0e..=0x10` in
    /// [`Self::from_boot42_arch`].  See that method's table.
    pub const fn from_boot0_arch(arch: u32) -> Option<Self> {
        match arch {
            0x0e0..=0x10f => Some(Self::Kepler),
            0x110..=0x11f => Some(Self::Maxwell1),
            0x120..=0x12f => Some(Self::Maxwell2),
            0x130..=0x13f => Some(Self::Pascal),
            // GV100 (0x140) and the Tegra194 integrated GV11B (0x150).
            0x140..=0x15f => Some(Self::Volta),
            0x160..=0x16f => Some(Self::Turing),
            0x170..=0x17f => Some(Self::Ampere),
            0x180..=0x18f => Some(Self::Hopper),
            0x190..=0x19f => Some(Self::Ada),
            0x1a0..=0x1af => Some(Self::Blackwell1),
            0x1b0..=0x1bf => Some(Self::Blackwell2),
            0x1c0..=0x1cf => Some(Self::Rubin),
            _ => None,
        }
    }

    /// GMMU page-table format version for this architecture family.
    pub const fn mmu_format(self) -> MmuFormat {
        match self {
            Self::Kepler | Self::Maxwell1 | Self::Maxwell2 => MmuFormat::Ver1,
            Self::Pascal | Self::Volta | Self::Turing | Self::Ampere | Self::Ada => MmuFormat::Ver2,
            Self::Hopper | Self::Blackwell1 | Self::Blackwell2 | Self::Rubin => MmuFormat::Ver3,
        }
    }

    /// Returns `true` for pre-GSP architectures (Kepler, Maxwell, Pascal, Volta).
    pub const fn is_pre_gsp(self) -> bool {
        matches!(
            self,
            Self::Kepler | Self::Maxwell1 | Self::Maxwell2 | Self::Pascal | Self::Volta
        )
    }

    /// Returns `true` for GSP-RM architectures (Turing, Ampere, Ada, Hopper, Blackwell).
    pub const fn uses_gsp_rm(self) -> bool {
        !self.is_pre_gsp()
    }

    /// Returns `true` for pre-Hopper families (`Maxwell1`..=`Ada`) where single-MSI requires
    /// an explicit BAR0 config-space mirror write (`NV_PCFG + NV_XVE_CYA_2`, `0x0008_8704 = 0`)
    /// to re-arm the XVE MSI latch after each interrupt.
    ///
    /// Matches `ogkm-580.178.04`:
    /// - `g_kernel_bif_nvoc.c:261-271` (`PDB_PROP_KBIF_USE_CONFIG_SPACE_TO_REARM_MSI`:
    ///   `NV_FALSE` on `GH100 | GB100..GB20C`, `NV_TRUE` default on `TU102..AD107` and earlier)
    /// - `g_kernel_bif_nvoc.c:597-599` (`kbifRearmMSI` -> `kbifRearmMSI_GM107` on `TU102..AD107`)
    /// - `kernel_bif_gm107.c:136-151` (`osGpuWriteReg032(pGpu, DEVICE_BASE(NV_PCFG) + NV_XVE_CYA_2, 0)`)
    /// - `unix_intr.c:586-596` (`osIsr` unconditionally calls `kbifCheckAndRearmMSI`)
    pub const fn uses_config_space_msi_rearm(self) -> bool {
        matches!(
            self,
            Self::Maxwell1
                | Self::Maxwell2
                | Self::Pascal
                | Self::Volta
                | Self::Turing
                | Self::Ampere
                | Self::Ada
        )
    }

    /// Returns `true` for `GA100+` GSP-RM families (`Ampere`, `Ada`, `Hopper`, `Blackwell1`,
    /// `Blackwell2`, `Rubin`) that implement `NV_PGSP + NV_PFALCON_FALCON_INTR_RETRIGGER(0)`
    /// (`0x11_03e8`). Turing (`TU102..TU117`) and pre-GSP families do not have this register.
    ///
    /// Matches `ogkm-580.178.04` `g_kernel_falcon_nvoc.c:645-649` (`kflcnIntrRetrigger_b3696a`
    /// no-op stub on `TU102..TU117`; `kflcnIntrRetrigger_GA100` on `GA100+`).
    pub const fn has_gsp_intr_retrigger(self) -> bool {
        matches!(
            self,
            Self::Ampere
                | Self::Ada
                | Self::Hopper
                | Self::Blackwell1
                | Self::Blackwell2
                | Self::Rubin
        )
    }

    /// Returns `true` for Blackwell display families (`NVDisplay v05_01+`: `GB10B`/`GB10C`
    /// and `GB202..GB20C`) where servicing the low-latency display vector (`DISP_LOW`) must
    /// pulse `NV_PDISP_FE_INTR_RETRIGGER(1)` (`0x0061_1F34 = 1`) before hardware will emit
    /// subsequent `VBLANK`/`AWAKEN`/`WIN_SEM` interrupts.
    ///
    /// Matches `ogkm-620.85.02`:
    /// - `g_kern_disp_nvoc.c:621-633` (`kdispIntrRetrigger_v05_01` on `GB10B | GB10C`
    ///   `DISPv0501` and `GB202..GB20C` `DISPv0502..v0504`; no-op stub otherwise)
    /// - `kern_disp_0501.c:420-431` (`NV_PDISP_FE_INTR_RETRIGGER(index)` = `0x0061_1F30 + 4*index`)
    /// - `kern_disp.c:1309, 1882` (called with `DISP_INTERRUPT_VECTOR_LOW_LATENCY = 1`)
    pub const fn has_disp_v05_intr_retrigger(self) -> bool {
        matches!(self, Self::Blackwell1 | Self::Blackwell2)
    }

    /// Returns `true` for Blackwell discrete/v05_02+ display families (`GB202..GB20C`,
    /// `DISPv0502..v0504`) where head VBLANK `LAST_DATA` enable lives in
    /// `NV_PDISP_FE_RM_INTR_EN1_HEAD_TIMING(head)` (`0x0061_1EF0 + 4*head`) instead of the
    /// `v04_00` `NV_PDISP_FE_RM_INTR_EN_HEAD_TIMING(head)` (`0x0061_1D80 + 4*head`).
    ///
    /// Matches `ogkm-620.85.02`:
    /// - `g_kernel_head_nvoc.c:174-225` (`kheadWriteVblankIntrEnable_KERNEL_v05_02` on
    ///   `GB202..GB20C`; `v04_00` on `TU102..AD107` and `GB10B`/`GB10C`)
    /// - `kernel_head_0502.c:41-59` (`NV_PDISP_FE_RM_INTR_EN1_HEAD_TIMING` bit 1 `LAST_DATA`)
    pub const fn uses_disp_v05_vblank_en1(self) -> bool {
        matches!(self, Self::Blackwell2)
    }
}

/// Single-MSI interrupt rearm, GSP Falcon retrigger, and NVDisplay v05_01+/v05_02+ interrupt
/// policy for `ga10x_events`.
///
/// Valid all-zero (`GspSingleMsiPolicy::ZERO`), matching the all-zero initialization invariant
/// of kernel `Events` storage.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GspSingleMsiPolicy {
    /// Write `NV_PCFG + NV_XVE_CYA_2` (`0x0008_8704 = 0`) to rearm single-MSI
    /// (`ogkm-580.178.04` `kernel_bif_gm107.c:136-151`, `unix_intr.c:586-596`).
    pub rearm_msi: bool,
    /// Write `NV_PGSP + NV_PFALCON_FALCON_INTR_RETRIGGER(0)` (`0x11_03e8 = 1`) after
    /// clearing GSP `SWGEN0`/`HALT` (`ogkm-580.178.04` `g_kernel_falcon_nvoc.c:645-649`).
    pub gsp_retrigger: bool,
    /// Write `NV_PDISP_FE_INTR_RETRIGGER(1)` (`0x0061_1F34 = 1`) after servicing
    /// `DISP_LOW` (`ogkm-620.85.02` `kern_disp_0501.c:420-431`, `kern_disp.c:1309, 1882`).
    pub disp_retrigger: bool,
    /// Use `NV_PDISP_FE_RM_INTR_EN1_HEAD_TIMING(head)` (`0x0061_1EF0 + 4*head`) instead of
    /// `0x0061_1D80 + 4*head` (`ogkm-620.85.02` `kernel_head_0502.c:41-59`).
    pub disp_vblank_en1: bool,
}

impl GspSingleMsiPolicy {
    /// Const all-zero policy matching `Default::default()` for static `Events` initialization.
    pub const ZERO: Self = Self {
        rearm_msi: false,
        gsp_retrigger: false,
        disp_retrigger: false,
        disp_vblank_en1: false,
    };

    /// Resolves the policy from an optional [`ArchFamily`]. Unknown families default to all
    /// flags `false`.
    pub const fn for_arch(arch: Option<ArchFamily>) -> Self {
        match arch {
            Some(a) => Self {
                rearm_msi: a.uses_config_space_msi_rearm(),
                gsp_retrigger: a.has_gsp_intr_retrigger(),
                disp_retrigger: a.has_disp_v05_intr_retrigger(),
                disp_vblank_en1: a.uses_disp_v05_vblank_en1(),
            },
            None => Self::ZERO,
        }
    }

    /// Resolves the policy directly from a decoded [`BootId`].
    pub const fn for_boot_id(boot_id: &BootId) -> Self {
        Self::for_arch(boot_id.arch_family())
    }

    /// Constrains `rearm_msi` to single-MSI mode (`nv_rs_irq_mode(irq) == MSI`), matching
    /// `ogkm-580.178.04` `kernel_bif.c:502-527` (`kbifCheckAndRearmMSI` only rearms XVE
    /// `NV_XVE_CYA_2` when single-MSI is active, never on MSI-X such as GA100 or INTx).
    /// `gsp_retrigger`, `disp_retrigger`, and `disp_vblank_en1` are hardware IP register
    /// policies and remain gated only by architecture.
    pub const fn with_single_msi(self, single_msi: bool) -> Self {
        Self {
            rearm_msi: self.rearm_msi && single_msi,
            gsp_retrigger: self.gsp_retrigger,
            disp_retrigger: self.disp_retrigger,
            disp_vblank_en1: self.disp_vblank_en1,
        }
    }

    /// Whether the single-MSI top-half ISR must write `NV_PCFG + NV_XVE_CYA_2 = 0` before
    /// returning, including on the `got == 0` early-return path
    /// (`ogkm-580.178.04` `unix_intr.c:586-596`, `kernel_bif.c:502-527`).
    pub const fn should_rearm_msi_on_isr_exit(self, _got: u32) -> bool {
        self.rearm_msi
    }

    /// Whether unmasking single-MSI interrupts must write `NV_PCFG + NV_XVE_CYA_2 = 0` after
    /// `TOP_EN_SET` to clear any pre-existing XVE MSI latch from boot or firmware.
    pub const fn should_rearm_msi_on_unmask(self) -> bool {
        self.rearm_msi
    }

    /// Whether acknowledging GSP Falcon `SWGEN0`/`HALT` bits (`ack != 0`) must also pulse
    /// `NV_PGSP + NV_PFALCON_FALCON_INTR_RETRIGGER(0)` (`0x11_03e8 = 1`).
    pub const fn should_retrigger_gsp(self, ack: u32) -> bool {
        ack != 0 && self.gsp_retrigger
    }

    /// Whether servicing `DISP_LOW` must pulse `NV_PDISP_FE_INTR_RETRIGGER(1)`
    /// (`0x0061_1F34 = 1`) so Blackwell `v05_01+` display hardware re-arms low-latency edges.
    pub const fn should_retrigger_disp(self) -> bool {
        self.disp_retrigger
    }

    /// Returns the per-head VBLANK `LAST_DATA` interrupt enable register address for `head`:
    /// `0x0061_1EF0 + 4*head` (`NV_PDISP_FE_RM_INTR_EN1_HEAD_TIMING`) on Blackwell `v05_02+`,
    /// or `0x0061_1D80 + 4*head` (`NV_PDISP_FE_RM_INTR_EN_HEAD_TIMING`) on `v04_00..v05_01`.
    pub const fn vblank_intr_en_reg(self, head: u32) -> u32 {
        let base = if self.disp_vblank_en1 {
            PDISP_HEAD_TIMING_EN1_BASE
        } else {
            PDISP_HEAD_TIMING_EN_BASE
        };
        base + 4 * head
    }
}

/// Top-half interrupt register offsets shared by `ga10x_events` and its host tests.
pub const GA10X_INTR_LEAF0: u32 = 0xb8_1000;
pub const GA10X_INTR_TOP0: u32 = 0xb8_1600;
pub const GA10X_INTR_TOP_EN_SET: u32 = 0xb8_1608;
pub const GA10X_INTR_TOP_EN_CLEAR: u32 = 0xb8_1610;
pub const GA10X_MSI_REARM: u32 = 0x0008_8704;
/// `NV_PDISP_FE_RM_INTR_EN_HEAD_TIMING(0)` (`v04_00..v05_01`, `kernel_head_0400.c:65`).
pub const PDISP_HEAD_TIMING_EN_BASE: u32 = 0x0061_1d80;
/// `NV_PDISP_FE_RM_INTR_EN1_HEAD_TIMING(0)` (`v05_02+`, `kernel_head_0502.c:48`).
pub const PDISP_HEAD_TIMING_EN1_BASE: u32 = 0x0061_1ef0;
/// `NV_PDISP_FE_INTR_RETRIGGER(DISP_INTERRUPT_VECTOR_LOW_LATENCY)` (`0x0061_1F30 + 4*1`,
/// `v05_01/dev_disp.h:35`, `g_kern_disp_nvoc.h:81`, `kern_disp_0501.c:430`).
pub const PDISP_FE_INTR_RETRIGGER_LOW: u32 = 0x0061_1f34;

/// Top-half ISR return codes matching `kernel-open/nvidia/irq_adapter.c` (`NONE=0, HANDLED=1, WAKE_THREAD=2`).
pub const GA10X_IRQ_NONE: u32 = 0;
pub const GA10X_IRQ_HANDLED: u32 = 1;
pub const GA10X_IRQ_WAKE_THREAD: u32 = 2;

/// Leaf-0 (`INTR_LEAF(0)`, vectors `0..32`) vector masks precomputed at IRQ setup.
/// Valid all-zero (`nonstall_bits = 0, other_bits = 0`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Leaf0Masks {
    /// Pure non-stall engine vectors in `INTR_LEAF(0)` (`slot != slot_gsp && slot != slot_disp`).
    pub nonstall_bits: u32,
    /// Non-engine vectors in `INTR_LEAF(0)` (`slot == slot_gsp || slot == slot_disp`).
    pub other_bits: u32,
}

impl Leaf0Masks {
    /// Classifies all vectors in `vecs` residing in leaf 0 (`vec < 32`).
    pub fn from_vecs(vecs: &[u32], slot_gsp: usize, slot_disp: usize) -> Self {
        let mut out = Self::default();
        for (slot, &v) in vecs.iter().enumerate() {
            if v < 32 {
                let bit = 1u32 << v;
                if slot == slot_gsp || slot == slot_disp {
                    out.other_bits |= bit;
                } else {
                    out.nonstall_bits |= bit;
                }
            }
        }
        out
    }

    /// Combined mask of every configured vector in leaf 0.
    #[inline]
    pub const fn any_bits(self) -> u32 {
        self.nonstall_bits | self.other_bits
    }
}

/// Decodes a leaf-0 read `v0` into `(clear_bits, engine_slots, non_engine_slots)`.
#[inline]
pub fn decode_leaf0_hits(
    v0: u32,
    vecs: &[u32],
    slot_gsp: usize,
    slot_disp: usize,
) -> (u32, u32, u32) {
    if v0 == u32::MAX {
        return (0, 0, 0);
    }
    let mut clear = 0u32;
    let mut engine = 0u32;
    let mut non_engine = 0u32;
    for (slot, &v) in vecs.iter().enumerate() {
        if v < 32 {
            let bit = 1u32 << v;
            if v0 & bit != 0 {
                clear |= bit;
                if slot == slot_gsp || slot == slot_disp {
                    non_engine |= 1u32 << slot;
                } else {
                    engine |= 1u32 << slot;
                }
            }
        }
    }
    (clear, engine, non_engine)
}

/// Hardware/OS callback surface for [`execute_ga10x_top`], monomorphized in `ga10x_events`
/// (zero indirect calls) and mocked in unit tests.
pub trait Ga10xTopBus {
    fn rd32(&mut self, addr: u32) -> u32;
    fn wr32(&mut self, addr: u32, val: u32);
    fn record_seen(&mut self, slot: usize);
    fn fast_post_nonstall(&mut self, engine_slots: u32) -> u32;
    fn queue_pending(&mut self, rm_slots: u32);
    fn service_fault(&mut self) -> u32;
    fn ack_gsp(&mut self);
    /// Returns `(wake_thread, disp_rm_events)`.
    fn ack_disp(&mut self) -> (bool, bool);
}

/// Configuration snapshot passed to [`execute_ga10x_top`].
#[derive(Clone, Copy)]
pub struct Ga10xTopConfig<'a> {
    pub vecs: &'a [u32],
    pub leaves: &'a [u32],
    pub top_mask: u32,
    pub leaf0: Leaf0Masks,
    pub msi_policy: GspSingleMsiPolicy,
    pub fault_attached: bool,
    pub fault_top_bit: u32,
    pub slot_gsp: usize,
    pub slot_disp: usize,
}

#[inline(always)]
fn record_slot_mask<B: Ga10xTopBus>(bus: &mut B, mut mask: u32) {
    while mask != 0 {
        let slot = mask.trailing_zeros() as usize;
        bus.record_seen(slot);
        mask &= mask - 1;
    }
}

#[inline(always)]
fn collect_top_leaves<B: Ga10xTopBus>(
    bus: &mut B,
    cfg: &Ga10xTopConfig<'_>,
    force_top_read: bool,
) -> (u32, bool) {
    let top_val = if force_top_read || cfg.leaves.len() > 1 || cfg.fault_attached {
        let v = bus.rd32(GA10X_INTR_TOP0);
        if v == 0 {
            return (0, false);
        }
        if v == u32::MAX {
            return (0, cfg.fault_attached);
        }
        Some(v)
    } else {
        None
    };
    let check_fault = cfg.fault_attached && top_val.is_some_and(|tv| (tv & cfg.fault_top_bit) != 0);
    let mut got = 0u32;
    for &leaf in cfg.leaves {
        if let Some(tv) = top_val
            && leaf < 64
            && (tv & (1 << (leaf / 2))) == 0
        {
            continue;
        }
        let leaf_addr = GA10X_INTR_LEAF0 + 4 * leaf;
        let v = bus.rd32(leaf_addr);
        if v == 0 || v == u32::MAX {
            continue;
        }
        let mut clear = 0u32;
        for (slot, &vec) in cfg.vecs.iter().enumerate() {
            if vec != u32::MAX && vec / 32 == leaf && v & (1 << (vec % 32)) != 0 {
                clear |= 1 << (vec % 32);
                got |= 1 << slot;
                bus.record_seen(slot);
            }
        }
        if clear != 0 {
            bus.wr32(leaf_addr, clear);
        }
    }
    (got, check_fault)
}

/// Top-half ISR core with leaf-0-first fast-path: checks and clears `INTR_LEAF(0)` and calls
/// `fast_post_nonstall` *before* reading `INTR_TOP(0)`, then services remaining leaves, faults,
/// `TOP_EN_CLEAR`/`TOP_EN_SET`, and single-MSI rearm.
#[inline(always)]
pub fn execute_ga10x_top<B: Ga10xTopBus>(bus: &mut B, cfg: &Ga10xTopConfig<'_>) -> u32 {
    let non_engine_mask = (1u32 << cfg.slot_gsp) | (1u32 << cfg.slot_disp);
    let mut got0 = 0u32;
    let mut rem0 = 0u32;
    let mut did_leaf0 = false;
    if cfg.leaf0.nonstall_bits != 0 {
        did_leaf0 = true;
        let v0 = bus.rd32(GA10X_INTR_LEAF0);
        if v0 != u32::MAX && (v0 & cfg.leaf0.any_bits()) != 0 {
            let (clear0, engine0, non_engine0) =
                decode_leaf0_hits(v0, cfg.vecs, cfg.slot_gsp, cfg.slot_disp);
            if clear0 != 0 {
                bus.wr32(GA10X_INTR_LEAF0, clear0);
            }
            if engine0 != 0 {
                record_slot_mask(bus, engine0);
                rem0 = bus.fast_post_nonstall(engine0);
                if rem0 != 0 {
                    bus.queue_pending(rem0);
                }
            }
            if non_engine0 != 0 {
                record_slot_mask(bus, non_engine0);
            }
            got0 = engine0 | non_engine0;
        }
    }

    let (got_rest, check_fault) = collect_top_leaves(bus, cfg, did_leaf0);
    let got = got0 | got_rest;
    let fault_rc = if check_fault {
        bus.service_fault()
    } else {
        GA10X_IRQ_NONE
    };
    if got == 0 {
        if cfg.msi_policy.should_rearm_msi_on_isr_exit(got) {
            bus.wr32(GA10X_MSI_REARM, 0);
        }
        return fault_rc;
    }

    if got & (1 << cfg.slot_gsp) != 0 {
        bus.ack_gsp();
    }
    let (vblank_wake, disp_rm_events) = if got & (1 << cfg.slot_disp) != 0 {
        bus.ack_disp()
    } else {
        (false, false)
    };
    let engine_rest = got_rest & !non_engine_mask;
    let rem_engine = if engine_rest != 0 {
        bus.fast_post_nonstall(engine_rest)
    } else {
        0
    };
    let rm_slots = (got & (1 << cfg.slot_gsp))
        | rem_engine
        | if disp_rm_events {
            1 << cfg.slot_disp
        } else {
            0
        };
    if rm_slots != 0 {
        bus.queue_pending(rm_slots);
    }
    // Match stock `kbifCheckAndRearmMSI_IMPL` (`kernel_bif.c:890-903`): single-MSI GPUs with
    // `PDB_PROP_KBIF_USE_CONFIG_SPACE_TO_REARM_MSI` (Maxwell..Ada) rearm via `kbifRearmMSI`
    // (`NV_XVE_CYA_2 = 0`) ONLY; Hopper/Blackwell and MSI-X/INTx retrigger via `TOP_EN_CLEAR/SET`.
    if cfg.msi_policy.should_rearm_msi_on_isr_exit(got) {
        bus.wr32(GA10X_MSI_REARM, 0);
    } else {
        bus.wr32(GA10X_INTR_TOP_EN_CLEAR, cfg.top_mask);
        bus.wr32(GA10X_INTR_TOP_EN_SET, cfg.top_mask);
    }
    if rem0 != 0 || rm_slots != 0 || vblank_wake || fault_rc == GA10X_IRQ_WAKE_THREAD {
        GA10X_IRQ_WAKE_THREAD
    } else {
        GA10X_IRQ_HANDLED
    }
}

/// GPU MMU page-table format version.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MmuFormat {
    /// Kepler / Maxwell (2-level PDE/PTE, 8-byte entries, 40-bit VA).
    ///
    /// NVIDIA 470's Kepler implementation and the 580 Maxwell implementation
    /// use the same PDE/PTE construction, entry width, index widths, page-table
    /// depth, page sizes, and VA width. Their architecture-property differences
    /// (such as swizzling and TLB invalidation support) do not change this
    /// page-table format.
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
///
/// `0xa06f` and `0xa16f` are the Kepler-era channel classes (`GPFIFO A` and
/// `GPFIFO B`); Maxwell inherited them, and the 470.256.02 Kepler target
/// uses them directly.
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
///
/// `0xa0b5` is the Kepler copy class, read out of the 470.256.02 oracle.
pub const fn is_copy_engine_class(class_id: u16) -> bool {
    matches!(
        class_id,
        0xa0b5
            | 0xb0b5
            | 0xc0b5
            | 0xc1b5
            | 0xc3b5
            | 0xc5b5
            | 0xc6b5
            | 0xc7b5
            | 0xc8b5
            | 0xc9b5
            | 0xcab5
    )
}

/// The 470 Kepler class sets distinguished by their supported-chip tuple.
///
/// The 470 tuple table identifies the earlier GK104/GK106/GK107 family as
/// architecture `0x0e` with implementations 4/6/7, GK110/GK110B as
/// architecture `0x0f` with implementations 0/1/2, and GK208B/GK208 as
/// architecture `0x10` with implementations 6/8. NVIDIA's published class
/// tables give the earlier family the A classes; GK110 uses the B
/// compute/graphics/channel classes; and GK208B/GK208 use the B
/// compute/graphics classes but the A channel class.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KeplerClassSet {
    GenerationA,
    GenerationB,
    GenerationBWithGenerationAChannel,
}

/// Selects the 470 Kepler class set from its supported-chip tuple.
///
/// The full tuple is required: implementation 6 occurs in both architecture
/// `0x0e` (GK106, class set A) and architecture `0x10` (GK208B, class set B
/// with the A channel class). Unsupported tuples conservatively retain the A
/// metadata; the separate 470 admission table is responsible for rejecting
/// them.
pub const fn kepler_class_set(boot42_arch: u32, boot42_impl: u32) -> KeplerClassSet {
    match (boot42_arch, boot42_impl) {
        (0x0f, 0..=2) => KeplerClassSet::GenerationB,
        (0x10, 6 | 8) => KeplerClassSet::GenerationBWithGenerationAChannel,
        _ => KeplerClassSet::GenerationA,
    }
}

/// Named primary class metadata, shared by HAL profiles and RM class translation.
/// These class IDs describe interfaces, not proof of engine presence or compatibility.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PrimaryClasses {
    pub compute: u16,
    pub graphics: u16,
    pub channel: u16,
    pub copy: u16,
}

impl PrimaryClasses {
    const fn new(compute: u16, graphics: u16, channel: u16, copy: u16) -> Self {
        Self {
            compute,
            graphics,
            channel,
            copy,
        }
    }
}

const fn kepler_primary_classes(class_set: KeplerClassSet) -> PrimaryClasses {
    match class_set {
        KeplerClassSet::GenerationA => PrimaryClasses::new(0xa0c0, 0xa097, 0xa06f, 0xa0b5),
        KeplerClassSet::GenerationB => PrimaryClasses::new(0xa1c0, 0xa197, 0xa16f, 0xa0b5),
        KeplerClassSet::GenerationBWithGenerationAChannel => {
            PrimaryClasses::new(0xa1c0, 0xa197, 0xa06f, 0xa0b5)
        }
    }
}

/// Selects the exact primary class metadata for a supported-chip tuple.
///
/// Kepler needs the full `(architecture, implementation)` tuple because
/// implementation 6 is present in two architectures with different class
/// sets. Other families already select their class set from the
/// implementation alone.
pub const fn primary_classes_for_chip(
    family: ArchFamily,
    boot42_arch: u32,
    boot42_impl: u32,
) -> PrimaryClasses {
    match family {
        ArchFamily::Kepler => kepler_primary_classes(kepler_class_set(boot42_arch, boot42_impl)),
        _ => primary_classes(family, boot42_impl),
    }
}

/// Select only the existing primary class metadata. The chip-admission,
/// firmware and physical qualification policies remain unchanged.
///
/// The Kepler rows are read out of the NVIDIA 470.256.02 oracle and the
/// published Kepler class tables (see
/// `analysis/closed-driver-470/KEPLER_FACTS.md` section 2.4). The class-ID
/// namespace is stable across driver generations: the low byte is the engine
/// role and the high byte is the chip instance. This family-only entry
/// returns Kepler's A-class baseline; use [`primary_classes_for_chip`] for
/// the exact GK110/GK208B/GK208 class set.
pub const fn primary_classes(family: ArchFamily, boot42_impl: u32) -> PrimaryClasses {
    match (family, boot42_impl) {
        (ArchFamily::Kepler, _) => kepler_primary_classes(KeplerClassSet::GenerationA),
        (ArchFamily::Maxwell1, _) => PrimaryClasses::new(0xb0c0, 0xb097, 0xb06f, 0xb0b5),
        (ArchFamily::Maxwell2, _) => PrimaryClasses::new(0xb1c0, 0xb197, 0xb06f, 0xb0b5),
        (ArchFamily::Pascal, 0) => PrimaryClasses::new(0xc0c0, 0xc097, 0xc06f, 0xc0b5),
        (ArchFamily::Pascal, _) => PrimaryClasses::new(0xc1c0, 0xc197, 0xc06f, 0xc1b5),
        (ArchFamily::Volta, _) => PrimaryClasses::new(0xc3c0, 0xc397, 0xc36f, 0xc3b5),
        (ArchFamily::Turing, _) => PrimaryClasses::new(0xc5c0, 0xc597, 0xc46f, 0xc5b5),
        (ArchFamily::Ampere, 0) => PrimaryClasses::new(0xc6c0, 0xc697, 0xc56f, 0xc6b5),
        (ArchFamily::Ampere, _) => PrimaryClasses::new(0xc7c0, 0xc797, 0xc56f, 0xc7b5),
        (ArchFamily::Ada, _) => PrimaryClasses::new(0xc9c0, 0xc997, 0xc56f, 0xc7b5),
        (ArchFamily::Hopper, _) => PrimaryClasses::new(0xcbc0, 0xcb97, 0xc86f, 0xc8b5),
        (ArchFamily::Blackwell1, _) => PrimaryClasses::new(0xcdc0, 0xcd97, 0xc96f, 0xc9b5),
        (ArchFamily::Blackwell2, _) => PrimaryClasses::new(0xcec0, 0xce97, 0xca6f, 0xcab5),
        (ArchFamily::Rubin, _) => PrimaryClasses::new(0xcfc0, 0xcf97, 0xcb6f, 0xcbb5),
    }
}

/// Legacy tuple interface; retained for existing callers.
pub const fn arch_classes(family: ArchFamily, boot42_impl: u32) -> (u16, u16, u16, u16) {
    let classes = primary_classes(family, boot42_impl);
    (
        classes.compute,
        classes.graphics,
        classes.channel,
        classes.copy,
    )
}

/// Resolves the static HAL profile for any discrete `(boot42_arch, boot42_impl)` pair
/// supported by NVIDIA 580.178.04.
pub fn profile_for(boot42_arch: u32, boot42_impl: u32) -> Option<ChipProfile> {
    let family = ArchFamily::from_boot42_arch(boot42_arch)?;
    let classes = primary_classes_for_chip(family, boot42_arch, boot42_impl);
    let usermode_class = match family {
        ArchFamily::Kepler | ArchFamily::Maxwell1 | ArchFamily::Maxwell2 | ArchFamily::Pascal => {
            None
        }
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
        compute_class: classes.compute,
        three_d_class: classes.graphics,
        channel_class: classes.channel,
        copy_engine_class: classes.copy,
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
    fn kepler_class_ids_match_the_470_oracle() {
        // The NVIDIA 470.256.02 oracle names Kepler's classes in its kernel
        // module and UVM module; the published class tables distinguish the
        // A and B sets. See `analysis/closed-driver-470/KEPLER_FACTS.md`
        // section 2.4.
        let gk104 = primary_classes_for_chip(ArchFamily::Kepler, 0x0e, 4);
        assert_eq!(gk104.compute, 0xa0c0);
        assert_eq!(gk104.graphics, 0xa097);
        assert_eq!(gk104.channel, 0xa06f);
        assert_eq!(gk104.copy, 0xa0b5);

        let gk110 = primary_classes_for_chip(ArchFamily::Kepler, 0x0f, 0);
        assert_eq!(gk110.compute, 0xa1c0);
        assert_eq!(gk110.graphics, 0xa197);
        assert_eq!(gk110.channel, 0xa16f);
        assert_eq!(gk110.copy, 0xa0b5);

        let gk208b = primary_classes_for_chip(ArchFamily::Kepler, 0x10, 6);
        assert_eq!(gk208b.compute, 0xa1c0);
        assert_eq!(gk208b.graphics, 0xa197);
        assert_eq!(gk208b.channel, 0xa06f);
        assert_eq!(gk208b.copy, 0xa0b5);

        let gk208 = primary_classes_for_chip(ArchFamily::Kepler, 0x10, 8);
        assert_eq!(gk208.compute, 0xa1c0);
        assert_eq!(gk208.graphics, 0xa197);
        assert_eq!(gk208.channel, 0xa06f);
        assert_eq!(gk208.copy, 0xa0b5);

        // The predicates must accept Kepler's classes.
        assert!(is_gpfifo_class(0xa06f));
        assert!(is_gpfifo_class(0xa16f));
        assert!(is_copy_engine_class(0xa0b5));

        // The class-ID namespace is shared across driver generations: the
        // 470 and 580 tables agree exactly on the architectures both
        // support, so Kepler's IDs are usable as-is.
        assert_eq!(
            primary_classes(ArchFamily::Maxwell1, 0),
            PrimaryClasses::new(0xb0c0, 0xb097, 0xb06f, 0xb0b5)
        );
        assert_eq!(
            primary_classes(ArchFamily::Pascal, 0),
            PrimaryClasses::new(0xc0c0, 0xc097, 0xc06f, 0xc0b5)
        );
        assert_eq!(
            primary_classes(ArchFamily::Volta, 0),
            PrimaryClasses::new(0xc3c0, 0xc397, 0xc36f, 0xc3b5)
        );
    }

    #[test]
    fn kepler_uvm_classes_come_from_the_470_uvm_tables() {
        // The 470 UVM's `host_table` entry is `0xa06f` and its `ce_table`
        // entry is `0xa0b5`; the compute class `0xa0c0` comes from the
        // kernel module's class dispatch.  Kepler has no access-counter
        // buffers, like Maxwell and Pascal.
        assert_eq!(
            crate::uvm::interface_abi::arch_uvm_classes(ArchFamily::Kepler),
            (0xa06f, 0xa0b5, 0xa0c0, 0)
        );
    }

    #[test]
    fn kepler_mmu_geometry_matches_the_470_uvm() {
        // `num_va_bits_kepler` = 0x28 (40), `entry_size_kepler` = 8 bytes,
        // `page_table_depth_kepler` = 1 (depths 0 and 1 are the PDE and PTE),
        // `index_bits_kepler_64` = 0xe (64 KiB pages) / 0xa (at depth 1), and
        // `index_bits_kepler_128` = 0xd / 0xf / 0xa. These are the same V1
        // format and geometry as Maxwell in the 580 oracle.
        use crate::gpu::cpu_rm_info::{
            bus_gart_info, BUS_INFO_INDEX_GPU_GART_SIZE, BUS_INFO_INDEX_GPU_GART_SIZE_HI,
        };
        assert_eq!(ArchFamily::Kepler.mmu_format(), MmuFormat::Ver1);
        // A 40-bit VA is 1 MiB << 20, so the GART size is 1 TiB: the low word
        // carries the MiB count (1 << 20) and the high word is 0.
        assert_eq!(
            bus_gart_info(BUS_INFO_INDEX_GPU_GART_SIZE, Some(ArchFamily::Kepler)),
            Some(1 << 20)
        );
        assert_eq!(
            bus_gart_info(BUS_INFO_INDEX_GPU_GART_SIZE_HI, Some(ArchFamily::Kepler)),
            Some(0)
        );
    }

    #[test]
    fn kepler_boot0_arch_decodes_without_pmc_boot_42() {
        // The 470.256.02 driver's architecture constants and its 82-row
        // supported-chip table agree: Kepler occupies the three architecture
        // values below Maxwell1 (GK100, GK110, GK200), and the legacy boot0
        // field carries the same family value scaled by 16.
        assert_eq!(ArchFamily::from_boot0_arch(0x0e0), Some(ArchFamily::Kepler));
        assert_eq!(ArchFamily::from_boot0_arch(0x0f0), Some(ArchFamily::Kepler));
        assert_eq!(ArchFamily::from_boot0_arch(0x100), Some(ArchFamily::Kepler));
        assert_eq!(ArchFamily::from_boot0_arch(0x10f), Some(ArchFamily::Kepler));
        assert_eq!(
            ArchFamily::from_boot0_arch(0x110),
            Some(ArchFamily::Maxwell1)
        );
        assert_eq!(ArchFamily::from_boot0_arch(0x0df), None);

        assert_eq!(ArchFamily::from_boot42_arch(0x0e), Some(ArchFamily::Kepler));
        assert_eq!(ArchFamily::from_boot42_arch(0x0f), Some(ArchFamily::Kepler));
        assert_eq!(ArchFamily::from_boot42_arch(0x10), Some(ArchFamily::Kepler));
        assert_eq!(
            ArchFamily::from_boot42_arch(0x11),
            Some(ArchFamily::Maxwell1)
        );
        assert_eq!(ArchFamily::from_boot42_arch(0x0d), None);

        // Kepler is pre-GSP: the 470 module carries no GMCAPI / GSP-RM.
        assert!(ArchFamily::Kepler.is_pre_gsp());
        assert!(!ArchFamily::Kepler.uses_gsp_rm());

        // Kepler shares Maxwell's two-level, 8-byte-entry, 40-bit V1
        // page-table format; Pascal moves to the five-level V2 format.
        assert_eq!(ArchFamily::Kepler.mmu_format(), MmuFormat::Ver1);
        assert_eq!(
            ArchFamily::Kepler.mmu_format(),
            ArchFamily::Maxwell1.mmu_format()
        );
        assert_ne!(
            ArchFamily::Kepler.mmu_format(),
            ArchFamily::Pascal.mmu_format()
        );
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

    #[test]
    fn uses_config_space_msi_rearm_matches_ogkm_580() {
        // Pre-Hopper families (`g_kernel_bif_nvoc.c:261-271, 597-599`; `kernel_bif_gm107.c:136-151`).
        for family in [
            ArchFamily::Maxwell1,
            ArchFamily::Maxwell2,
            ArchFamily::Pascal,
            ArchFamily::Volta,
            ArchFamily::Turing,
            ArchFamily::Ampere,
            ArchFamily::Ada,
        ] {
            assert!(
                family.uses_config_space_msi_rearm(),
                "{family:?} must use config-space MSI rearm (0x88704 = 0)"
            );
        }
        // Hopper / Blackwell / Rubin (`PDB_PROP_KBIF_USE_CONFIG_SPACE_TO_REARM_MSI == NV_FALSE`).
        for family in [
            ArchFamily::Hopper,
            ArchFamily::Blackwell1,
            ArchFamily::Blackwell2,
            ArchFamily::Rubin,
        ] {
            assert!(
                !family.uses_config_space_msi_rearm(),
                "{family:?} must NOT use legacy XVE config-space MSI rearm"
            );
        }
        // Cross-check every 580.178.04 discrete chip tuple in `hardware::CHIPS`.
        for chip in &hardware::CHIPS {
            if chip.architecture == 0 || chip.soc != 0 {
                continue;
            }
            let family = ArchFamily::from_boot42_arch(chip.architecture).unwrap();
            // Note: Ada is arch 0x19 while Hopper is 0x18; pre-Hopper + Ada use 0x88704.
            let expected = chip.architecture <= 0x17 || chip.architecture == 0x19;
            assert_eq!(
                family.uses_config_space_msi_rearm(),
                expected,
                "arch={:#x} impl={:#x} ({family:?})",
                chip.architecture,
                chip.implementation
            );
        }
        // Explicit representative BootIds: TU106, GA100, GA102, AD102, AD107 vs GH100, GB100, GB202, GB205.
        for boot42 in [
            0x1620_00a1, // TU102
            0x1660_00a1, // TU106
            0x1670_00a1, // TU117
            0x1700_00a1, // GA100
            0x1720_00a1, // GA102
            0x1770_00a1, // GA107
            0x1920_00a1, // AD102
            0x1970_00a1, // AD107
        ] {
            let id = BootId::decode(boot42, boot42);
            assert!(id.arch_family().unwrap().uses_config_space_msi_rearm());
        }
        for boot42 in [
            0x1800_00a1, // GH100
            0x1a00_00a1, // GB100
            0x1ab0_00a1, // GB10B
            0x1b20_00a1, // GB202
            0x1b50_00a1, // GB205
            0x1bc0_00a1, // GB20C
        ] {
            let id = BootId::decode(boot42, boot42);
            assert!(!id.arch_family().unwrap().uses_config_space_msi_rearm());
        }
    }

    #[test]
    fn has_gsp_intr_retrigger_matches_ogkm_580() {
        // Pre-GSP and Turing (`g_kernel_falcon_nvoc.c:645-649` -> `kflcnIntrRetrigger_b3696a`).
        for family in [
            ArchFamily::Maxwell1,
            ArchFamily::Maxwell2,
            ArchFamily::Pascal,
            ArchFamily::Volta,
            ArchFamily::Turing,
        ] {
            assert!(
                !family.has_gsp_intr_retrigger(),
                "{family:?} must NOT write GA100+ GSP_INTR_RETRIGGER (0x1103e8)"
            );
        }
        // GA100+ (`g_kernel_falcon_nvoc.c:645-653` -> `kflcnIntrRetrigger_GA100`).
        for family in [
            ArchFamily::Ampere,
            ArchFamily::Ada,
            ArchFamily::Hopper,
            ArchFamily::Blackwell1,
            ArchFamily::Blackwell2,
            ArchFamily::Rubin,
        ] {
            assert!(
                family.has_gsp_intr_retrigger(),
                "{family:?} must enable GA100+ GSP_INTR_RETRIGGER (0x1103e8)"
            );
        }
        // Cross-check every 580.178.04 discrete chip tuple in `hardware::CHIPS`.
        for chip in &hardware::CHIPS {
            if chip.architecture == 0 || chip.soc != 0 {
                continue;
            }
            let family = ArchFamily::from_boot42_arch(chip.architecture).unwrap();
            let expected = chip.architecture >= 0x17;
            assert_eq!(
                family.has_gsp_intr_retrigger(),
                expected,
                "arch={:#x} impl={:#x} ({family:?})",
                chip.architecture,
                chip.implementation
            );
        }
    }

    #[test]
    fn gsp_single_msi_policy_covers_unmask_spurious_and_gsp_retrigger() {
        // Safe all-zero / unknown-chip default.
        let unknown = GspSingleMsiPolicy::for_boot_id(&BootId::decode(0, 0));
        assert_eq!(unknown, GspSingleMsiPolicy::default());
        assert!(!unknown.should_rearm_msi_on_unmask());
        assert!(!unknown.should_rearm_msi_on_isr_exit(0));
        assert!(!unknown.should_rearm_msi_on_isr_exit(1));
        assert!(!unknown.should_retrigger_gsp(0x40));

        // Turing (TU106): must rearm single-MSI on unmask, normal exit, AND `got == 0`,
        // and must NEVER write unmapped GA100+ `GSP_INTR_RETRIGGER`.
        let tu106 = GspSingleMsiPolicy::for_boot_id(&BootId::decode(0x1660_00a1, 0x1660_00a1));
        assert!(tu106.rearm_msi);
        assert!(!tu106.gsp_retrigger);
        assert!(tu106.should_rearm_msi_on_unmask());
        assert!(tu106.should_rearm_msi_on_isr_exit(0));
        assert!(tu106.should_rearm_msi_on_isr_exit(1 << 0));
        assert!(tu106.should_rearm_msi_on_isr_exit(1 << 11));
        assert!(!tu106.should_retrigger_gsp(0));
        assert!(!tu106.should_retrigger_gsp(0x40));
        assert!(!tu106.should_retrigger_gsp(0x50));

        // Ampere (GA102) & Ada (AD102): rearm single-MSI on all paths AND retrigger GSP on ack.
        for boot42 in [0x1720_00a1, 0x1920_00a1] {
            let pol = GspSingleMsiPolicy::for_boot_id(&BootId::decode(boot42, boot42));
            assert!(pol.rearm_msi);
            assert!(pol.gsp_retrigger);
            assert!(pol.should_rearm_msi_on_unmask());
            assert!(pol.should_rearm_msi_on_isr_exit(0));
            assert!(pol.should_rearm_msi_on_isr_exit(1 << 11));
            assert!(!pol.should_retrigger_gsp(0));
            assert!(pol.should_retrigger_gsp(0x40));
            assert!(pol.should_retrigger_gsp(0x10));
        }

        // Hopper (GH100) & Blackwell (GB202): TOP_EN retrigger only (no 0x88704 write),
        // with GA100+ GSP Falcon retrigger enabled.
        for boot42 in [0x1800_00a1, 0x1b20_00a1] {
            let pol = GspSingleMsiPolicy::for_boot_id(&BootId::decode(boot42, boot42));
            assert!(!pol.rearm_msi);
            assert!(pol.gsp_retrigger);
            assert!(!pol.should_rearm_msi_on_unmask());
            assert!(!pol.should_rearm_msi_on_isr_exit(0));
            assert!(!pol.should_rearm_msi_on_isr_exit(1 << 0));
            assert!(!pol.should_retrigger_gsp(0));
            assert!(pol.should_retrigger_gsp(0x40));
        }

        // Non-single-MSI modes (MSI-X such as GA100 or legacy INTx) must suppress XVE
        // single-MSI rearm while preserving the architecture-gated GSP Falcon retrigger.
        let ga100_msix = GspSingleMsiPolicy::for_boot_id(&BootId::decode(0x1700_00a1, 0x1700_00a1))
            .with_single_msi(false);
        assert!(!ga100_msix.rearm_msi);
        assert!(ga100_msix.gsp_retrigger);
        assert!(!ga100_msix.should_rearm_msi_on_unmask());
        assert!(!ga100_msix.should_rearm_msi_on_isr_exit(0));
        assert!(ga100_msix.should_retrigger_gsp(0x40));

        let tu106_intx = tu106.with_single_msi(false);
        assert!(!tu106_intx.rearm_msi);
        assert!(!tu106_intx.gsp_retrigger);
        assert_eq!(tu106.with_single_msi(true), tu106);
    }

    #[test]
    fn disp_v05_intr_policy_matches_ogkm_620() {
        // Pre-Blackwell families: v04_00 VBLANK enable (0x611d80 + 4*head), no DISP retrigger.
        for family in [
            ArchFamily::Maxwell1,
            ArchFamily::Maxwell2,
            ArchFamily::Pascal,
            ArchFamily::Volta,
            ArchFamily::Turing,
            ArchFamily::Ampere,
            ArchFamily::Hopper,
            ArchFamily::Ada,
        ] {
            assert!(
                !family.has_disp_v05_intr_retrigger(),
                "{family:?} must NOT write v05_01+ NV_PDISP_FE_INTR_RETRIGGER(1)"
            );
            assert!(
                !family.uses_disp_v05_vblank_en1(),
                "{family:?} must NOT use v05_02+ NV_PDISP_FE_RM_INTR_EN1_HEAD_TIMING"
            );
        }

        // Blackwell1 (GB10B/GB10C, DISPv0501): retrigger enabled, still uses v04_00 EN_HEAD_TIMING.
        let gb10b = GspSingleMsiPolicy::for_boot_id(&BootId::decode(0x1ab0_00a1, 0x1ab0_00a1));
        assert!(gb10b.should_retrigger_disp());
        assert!(!gb10b.disp_vblank_en1);
        assert_eq!(gb10b.vblank_intr_en_reg(0), 0x0061_1d80);
        assert_eq!(gb10b.vblank_intr_en_reg(3), 0x0061_1d8c);

        // Blackwell2 (GB202..GB20C, e.g. GB203 RTX 5070 Ti `0x1b30_00a1`): both retrigger and
        // EN1_HEAD_TIMING (`0x0061_1ef0 + 4*head`), preserved regardless of MSI/MSI-X mode.
        for boot42 in [0x1b20_00a1, 0x1b30_00a1, 0x1b60_00a1, 0x1b70_00a1] {
            let pol = GspSingleMsiPolicy::for_boot_id(&BootId::decode(boot42, boot42))
                .with_single_msi(false);
            assert!(!pol.rearm_msi);
            assert!(pol.gsp_retrigger);
            assert!(pol.should_retrigger_disp());
            assert!(pol.disp_vblank_en1);
            assert_eq!(pol.vblank_intr_en_reg(0), 0x0061_1ef0);
            assert_eq!(pol.vblank_intr_en_reg(1), 0x0061_1ef4);
            assert_eq!(pol.vblank_intr_en_reg(2), 0x0061_1ef8);
            assert_eq!(pol.vblank_intr_en_reg(3), 0x0061_1efc);
        }

        // Ada (AD102) keeps pre-Blackwell VBLANK enable and no DISP retrigger.
        let ad102 = GspSingleMsiPolicy::for_boot_id(&BootId::decode(0x1920_00a1, 0x1920_00a1));
        assert!(!ad102.should_retrigger_disp());
        assert!(!ad102.disp_vblank_en1);
        assert_eq!(ad102.vblank_intr_en_reg(0), 0x0061_1d80);
        assert_eq!(ad102.vblank_intr_en_reg(3), 0x0061_1d8c);
        assert_eq!(PDISP_FE_INTR_RETRIGGER_LOW, 0x0061_1f34);
        assert_eq!(GspSingleMsiPolicy::ZERO, GspSingleMsiPolicy::default());
    }

    mod leaf0_tests {
        extern crate std;
        use super::*;

        #[derive(Clone, Debug, PartialEq, Eq)]
        enum BusEvent {
            Rd(u32),
            Wr(u32, u32),
            Seen(usize),
            FastPost(u32),
            Pending(u32),
            ServiceFault,
            AckGsp,
            AckDisp,
        }

        struct MockTopBus {
            reads: std::collections::VecDeque<(u32, u32)>,
            events: std::vec::Vec<BusEvent>,
            fault_rc: u32,
            fast_rem: u32,
            disp_ret: (bool, bool),
        }

        impl MockTopBus {
            fn new(reads: &[(u32, u32)]) -> Self {
                Self {
                    reads: reads.iter().copied().collect(),
                    events: std::vec::Vec::new(),
                    fault_rc: GA10X_IRQ_NONE,
                    fast_rem: 0,
                    disp_ret: (false, false),
                }
            }
        }

        impl Ga10xTopBus for MockTopBus {
            fn rd32(&mut self, addr: u32) -> u32 {
                self.events.push(BusEvent::Rd(addr));
                match self.reads.front().copied() {
                    Some((expected, val)) if expected == addr => {
                        self.reads.pop_front();
                        val
                    }
                    _ => 0,
                }
            }
            fn wr32(&mut self, addr: u32, val: u32) {
                self.events.push(BusEvent::Wr(addr, val));
            }
            fn record_seen(&mut self, slot: usize) {
                self.events.push(BusEvent::Seen(slot));
            }
            fn fast_post_nonstall(&mut self, engine_slots: u32) -> u32 {
                self.events.push(BusEvent::FastPost(engine_slots));
                engine_slots & self.fast_rem
            }
            fn queue_pending(&mut self, rm_slots: u32) {
                self.events.push(BusEvent::Pending(rm_slots));
            }
            fn service_fault(&mut self) -> u32 {
                self.events.push(BusEvent::ServiceFault);
                self.fault_rc
            }
            fn ack_gsp(&mut self) {
                self.events.push(BusEvent::AckGsp);
            }
            fn ack_disp(&mut self) -> (bool, bool) {
                self.events.push(BusEvent::AckDisp);
                self.disp_ret
            }
        }

        fn ad102_vecs() -> [u32; 29] {
            let mut vecs = [u32::MAX; 29];
            vecs[0] = 0; // GR0 nonstall in leaf 0
            vecs[3] = 7; // CE2 nonstall in leaf 0
            vecs[4] = 8; // CE3 nonstall in leaf 0
            vecs[11] = 0x9b; // SLOT_GSP in leaf 4
            vecs[12] = 0x9a; // SLOT_DISP in leaf 4
            vecs
        }

        #[test]
        fn leaf0_fast_path_posts_before_intr_top_and_handles_mixed_and_spurious() {
            let vecs = ad102_vecs();
            let leaf0 = Leaf0Masks::from_vecs(&vecs, 11, 12);
            assert_eq!(leaf0.nonstall_bits, (1 << 0) | (1 << 7) | (1 << 8));
            assert_eq!(leaf0.other_bits, 0);

            let ada_msi =
                GspSingleMsiPolicy::for_boot_id(&BootId::decode(0x1920_00a1, 0x1920_00a1));
            let leaves = [0u32, 4u32];
            let cfg = Ga10xTopConfig {
                vecs: &vecs,
                leaves: &leaves,
                top_mask: 0x5,
                leaf0,
                msi_policy: ada_msi,
                fault_attached: true,
                fault_top_bit: 1 << 1, // leaf 2 fault subtree
                slot_gsp: 11,
                slot_disp: 12,
            };

            // 1. Pure leaf-0 non-stall compute IRQ: fast_post_nonstall fires BEFORE reading INTR_TOP(0),
            //    and INTR_TOP(0)==0 skips re-reading leaf 0; AD102 single-MSI rearms via MSI_REARM
            //    only (no redundant TOP_EN_CLEAR/SET, matching stock `kernel_bif.c:890-898`).
            let mut bus = MockTopBus::new(&[(GA10X_INTR_LEAF0, 1 << 0), (GA10X_INTR_TOP0, 0)]);
            assert_eq!(execute_ga10x_top(&mut bus, &cfg), GA10X_IRQ_HANDLED);
            assert!(bus.reads.is_empty());
            assert_eq!(
                bus.events,
                std::vec![
                    BusEvent::Rd(GA10X_INTR_LEAF0),
                    BusEvent::Wr(GA10X_INTR_LEAF0, 1 << 0),
                    BusEvent::Seen(0),
                    BusEvent::FastPost(1 << 0),
                    BusEvent::Rd(GA10X_INTR_TOP0),
                    BusEvent::Wr(GA10X_MSI_REARM, 0),
                ]
            );

            // 2. Mixed leaf-0 (CE2) + leaf-4 (GSP+DISP) + leaf-2 (UVM fault): fast_post fires before INTR_TOP(0),
            //    leaf 0 is NOT re-read since tv & 1 == 0, fault + GSP + DISP run, returns WAKE_THREAD.
            let mut bus = MockTopBus::new(&[
                (GA10X_INTR_LEAF0, 1 << 7),
                (GA10X_INTR_TOP0, (1 << 1) | (1 << 2)),
                (
                    GA10X_INTR_LEAF0 + 4 * 4,
                    (1 << (0x9b % 32)) | (1 << (0x9a % 32)),
                ),
            ]);
            bus.fault_rc = GA10X_IRQ_WAKE_THREAD;
            bus.disp_ret = (false, true);
            assert_eq!(execute_ga10x_top(&mut bus, &cfg), GA10X_IRQ_WAKE_THREAD);
            assert!(bus.reads.is_empty());
            assert_eq!(
                bus.events,
                std::vec![
                    BusEvent::Rd(GA10X_INTR_LEAF0),
                    BusEvent::Wr(GA10X_INTR_LEAF0, 1 << 7),
                    BusEvent::Seen(3),
                    BusEvent::FastPost(1 << 3),
                    BusEvent::Rd(GA10X_INTR_TOP0),
                    BusEvent::Rd(GA10X_INTR_LEAF0 + 16),
                    BusEvent::Seen(11),
                    BusEvent::Seen(12),
                    BusEvent::Wr(
                        GA10X_INTR_LEAF0 + 16,
                        (1 << (0x9b % 32)) | (1 << (0x9a % 32))
                    ),
                    BusEvent::ServiceFault,
                    BusEvent::AckGsp,
                    BusEvent::AckDisp,
                    BusEvent::Pending((1 << 11) | (1 << 12)),
                    BusEvent::Wr(GA10X_MSI_REARM, 0),
                ]
            );

            // 3. Pure stall/fault IRQ (leaf 0 idle): leaf 0 is read once, not re-read when tv & 1 == 0.
            let mut bus = MockTopBus::new(&[
                (GA10X_INTR_LEAF0, 0),
                (GA10X_INTR_TOP0, 1 << 2),
                (GA10X_INTR_LEAF0 + 16, 1 << (0x9b % 32)),
            ]);
            assert_eq!(execute_ga10x_top(&mut bus, &cfg), GA10X_IRQ_WAKE_THREAD);
            assert!(bus.reads.is_empty());
            assert!(!bus
                .events
                .iter()
                .any(|e| matches!(e, BusEvent::FastPost(_))));

            // 4. Spurious got == 0 with single-MSI still rearms MSI and returns NONE.
            let mut bus = MockTopBus::new(&[(GA10X_INTR_LEAF0, 0), (GA10X_INTR_TOP0, 0)]);
            assert_eq!(execute_ga10x_top(&mut bus, &cfg), GA10X_IRQ_NONE);
            assert_eq!(
                bus.events,
                std::vec![
                    BusEvent::Rd(GA10X_INTR_LEAF0),
                    BusEvent::Rd(GA10X_INTR_TOP0),
                    BusEvent::Wr(GA10X_MSI_REARM, 0),
                ]
            );

            // 5. Racing leaf-0 edge arriving between Rd(INTR_LEAF0) and Rd(INTR_TOP0) is still caught!
            let mut bus = MockTopBus::new(&[
                (GA10X_INTR_LEAF0, 0),
                (GA10X_INTR_TOP0, 1 << 0),
                (GA10X_INTR_LEAF0, 1 << 8),
            ]);
            assert_eq!(execute_ga10x_top(&mut bus, &cfg), GA10X_IRQ_HANDLED);
            assert!(bus.reads.is_empty());
            assert!(bus.events.contains(&BusEvent::FastPost(1 << 4)));

            // 6. Pure leaf-0 non-stall IRQ where fast_post_nonstall falls back (`rem0 != 0`, e.g.
            //    SemaphoreSurface / kernel callback) MUST queue `rem0` AND return `GA10X_IRQ_WAKE_THREAD`.
            let mut bus = MockTopBus::new(&[(GA10X_INTR_LEAF0, 1 << 0), (GA10X_INTR_TOP0, 0)]);
            bus.fast_rem = 1 << 0;
            assert_eq!(execute_ga10x_top(&mut bus, &cfg), GA10X_IRQ_WAKE_THREAD);
            assert!(bus.reads.is_empty());
            assert_eq!(
                bus.events,
                std::vec![
                    BusEvent::Rd(GA10X_INTR_LEAF0),
                    BusEvent::Wr(GA10X_INTR_LEAF0, 1 << 0),
                    BusEvent::Seen(0),
                    BusEvent::FastPost(1 << 0),
                    BusEvent::Pending(1 << 0),
                    BusEvent::Rd(GA10X_INTR_TOP0),
                    BusEvent::Wr(GA10X_MSI_REARM, 0),
                ]
            );

            // 7. Fault-only IRQ (got == 0, fault_attached == true) still rearms single-MSI
            //    before returning fault_rc (HANDLED or WAKE_THREAD).
            for fault_rc in [GA10X_IRQ_HANDLED, GA10X_IRQ_WAKE_THREAD] {
                let mut bus = MockTopBus::new(&[(GA10X_INTR_LEAF0, 0), (GA10X_INTR_TOP0, 1 << 1)]);
                bus.fault_rc = fault_rc;
                assert_eq!(execute_ga10x_top(&mut bus, &cfg), fault_rc);
                assert!(bus.reads.is_empty());
                assert_eq!(
                    bus.events,
                    std::vec![
                        BusEvent::Rd(GA10X_INTR_LEAF0),
                        BusEvent::Rd(GA10X_INTR_TOP0),
                        BusEvent::ServiceFault,
                        BusEvent::Wr(GA10X_MSI_REARM, 0),
                    ]
                );
            }
        }

        #[test]
        fn single_msi_rearm_skips_top_en_retrigger_while_non_rearm_emits_it() {
            let vecs = ad102_vecs();
            let leaf0 = Leaf0Masks::from_vecs(&vecs, 11, 12);
            let leaves = [0u32, 4u32];

            // Turing (TU106), Ampere (GA102), and Ada (AD102) in single-MSI mode:
            // rearm_msi == true -> write ONLY GA10X_MSI_REARM, never TOP_EN_CLEAR/SET.
            for boot42 in [0x1660_00a1u32, 0x1720_00a1, 0x1920_00a1] {
                let pol = GspSingleMsiPolicy::for_boot_id(&BootId::decode(boot42, boot42))
                    .with_single_msi(true);
                assert!(pol.rearm_msi);
                let cfg = Ga10xTopConfig {
                    vecs: &vecs,
                    leaves: &leaves,
                    top_mask: 0x5,
                    leaf0,
                    msi_policy: pol,
                    fault_attached: false,
                    fault_top_bit: 0,
                    slot_gsp: 11,
                    slot_disp: 12,
                };
                let mut bus = MockTopBus::new(&[(GA10X_INTR_LEAF0, 1 << 0), (GA10X_INTR_TOP0, 0)]);
                assert_eq!(execute_ga10x_top(&mut bus, &cfg), GA10X_IRQ_HANDLED);
                assert!(bus.events.contains(&BusEvent::Wr(GA10X_MSI_REARM, 0)));
                assert!(!bus.events.iter().any(|e| matches!(
                    e,
                    BusEvent::Wr(GA10X_INTR_TOP_EN_CLEAR | GA10X_INTR_TOP_EN_SET, _)
                )));
            }

            // Hopper (GH100), Blackwell (GB202), and AD102 MSI-X / INTx:
            // rearm_msi == false -> write TOP_EN_CLEAR + TOP_EN_SET, never GA10X_MSI_REARM.
            let non_rearm_policies = [
                GspSingleMsiPolicy::for_boot_id(&BootId::decode(0x1800_00a1, 0x1800_00a1)),
                GspSingleMsiPolicy::for_boot_id(&BootId::decode(0x1b20_00a1, 0x1b20_00a1)),
                GspSingleMsiPolicy::for_boot_id(&BootId::decode(0x1920_00a1, 0x1920_00a1))
                    .with_single_msi(false),
                GspSingleMsiPolicy::default(),
            ];
            for pol in non_rearm_policies {
                assert!(!pol.rearm_msi);
                let cfg = Ga10xTopConfig {
                    vecs: &vecs,
                    leaves: &leaves,
                    top_mask: 0x5,
                    leaf0,
                    msi_policy: pol,
                    fault_attached: false,
                    fault_top_bit: 0,
                    slot_gsp: 11,
                    slot_disp: 12,
                };
                let mut bus = MockTopBus::new(&[(GA10X_INTR_LEAF0, 1 << 0), (GA10X_INTR_TOP0, 0)]);
                assert_eq!(execute_ga10x_top(&mut bus, &cfg), GA10X_IRQ_HANDLED);
                assert_eq!(
                    bus.events,
                    std::vec![
                        BusEvent::Rd(GA10X_INTR_LEAF0),
                        BusEvent::Wr(GA10X_INTR_LEAF0, 1 << 0),
                        BusEvent::Seen(0),
                        BusEvent::FastPost(1 << 0),
                        BusEvent::Rd(GA10X_INTR_TOP0),
                        BusEvent::Wr(GA10X_INTR_TOP_EN_CLEAR, 0x5),
                        BusEvent::Wr(GA10X_INTR_TOP_EN_SET, 0x5),
                    ]
                );
            }
        }
    }
}
