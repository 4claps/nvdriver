//! Reusable resource providers for the existing admitted split-RM route.
//! Defaults preserve current behaviour, not hardware admission or qualification.
use super::chip_arch::{primary_classes, ArchFamily, BootId};
use super::ga10x_gsp::main_ctx_buffer_size;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MemoryKinds {
    Existing,
    GenericOnly,
}

impl MemoryKinds {
    pub const fn for_existing_boot(boot: BootId) -> Self {
        if matches!(boot.arch_family(), Some(ArchFamily::Blackwell2)) {
            Self::GenericOnly
        } else {
            Self::Existing
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GraphicsResources {
    pub default_context_sizes: [u64; 3],
    pub golden_classes: (u32, u32),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ContextSizes {
    pub bytes: [u64; 3],
    /// Bit i indicates that slot i was reported by firmware, not a default.
    pub observed_mask: u8,
}

impl GraphicsResources {
    pub const fn default_context_sizes_for_boot(boot: BootId) -> [u64; 3] {
        match boot.arch_family() {
            Some(ArchFamily::Turing) => [0x18_0000, 0x1_0000, 0x5000],
            Some(ArchFamily::Hopper) => [0x24_0000, 0x2_0000, 0x8000],
            Some(ArchFamily::Blackwell1 | ArchFamily::Blackwell2 | ArchFamily::Rubin) => {
                [0x28_0000, 0x2_0000, 0x8000]
            }
            _ => [0x19_6000, 0x1_1b00, 0x5000],
        }
    }

    /// Preserve the historical Rubin golden capture compatibility classes,
    /// separately from the primary class metadata.
    pub const fn golden_classes_for_boot(boot: BootId) -> (u32, u32) {
        match boot.arch_family() {
            Some(ArchFamily::Rubin) => (0xca6f, 0xce97),
            Some(f) if f.uses_gsp_rm() => {
                let classes = primary_classes(f, boot.implementation);
                (classes.channel as u32, classes.graphics as u32)
            }
            _ => (0xc56f, 0xc797),
        }
    }

    pub const fn for_existing_boot(boot: BootId) -> Self {
        Self {
            default_context_sizes: Self::default_context_sizes_for_boot(boot),
            golden_classes: Self::golden_classes_for_boot(boot),
        }
    }

    pub const fn resolve_context_sizes(
        self,
        reported: [u32; 3],
        max_subctx: u32,
        per_subctx_header: bool,
    ) -> ContextSizes {
        Self::resolve_sizes(
            self.default_context_sizes,
            reported,
            max_subctx,
            per_subctx_header,
        )
    }

    pub const fn context_sizes_for_boot(
        boot: BootId,
        reported: [u32; 3],
        max_subctx: u32,
        per_subctx_header: bool,
    ) -> ContextSizes {
        Self::resolve_sizes(
            Self::default_context_sizes_for_boot(boot),
            reported,
            max_subctx,
            per_subctx_header,
        )
    }

    const fn resolve_sizes(
        defaults: [u64; 3],
        reported: [u32; 3],
        max_subctx: u32,
        per_subctx_header: bool,
    ) -> ContextSizes {
        let mut bytes = defaults;
        let mut observed_mask = 0;
        if reported[0] != 0 {
            bytes[0] = main_ctx_buffer_size(reported[0], max_subctx, per_subctx_header);
            observed_mask |= 1;
        }
        if reported[1] != 0 {
            bytes[1] = reported[1] as u64;
            observed_mask |= 2;
        }
        if reported[2] != 0 {
            bytes[2] = reported[2] as u64;
            observed_mask |= 4;
        }
        ContextSizes {
            bytes,
            observed_mask,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ResourceProfile {
    pub graphics: GraphicsResources,
    pub memory_kinds: MemoryKinds,
}

impl ResourceProfile {
    /// Select independently reusable resource policies for an existing route.
    /// Golden capture deliberately retains its historical Rubin compatibility
    /// classes; these differ from the primary class metadata. Do not infer
    /// new hardware support from a fallback or a known family number.
    pub const fn for_existing_boot(boot: BootId) -> Self {
        Self {
            graphics: GraphicsResources::for_existing_boot(boot),
            memory_kinds: MemoryKinds::for_existing_boot(boot),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_existing_boot_selectors_match_previous_kernel_policy() {
        for arch in 0..64 {
            for implementation in 0..16 {
                let boot = BootId::decode(0, arch << 24 | implementation << 20);
                let selected = ResourceProfile::for_existing_boot(boot);
                let sizes = match arch {
                    0x16 => [0x18_0000, 0x1_0000, 0x5000],
                    0x18 => [0x24_0000, 0x2_0000, 0x8000],
                    0x1a..=0x1c => [0x28_0000, 0x2_0000, 0x8000],
                    _ => [0x19_6000, 0x1_1b00, 0x5000],
                };
                let classes = match arch {
                    0x16 => (0xc46f, 0xc597),
                    0x17 if implementation == 0 => (0xc56f, 0xc697),
                    0x19 => (0xc56f, 0xc997),
                    0x18 => (0xc86f, 0xcb97),
                    0x1a => (0xc96f, 0xcd97),
                    0x1b | 0x1c => (0xca6f, 0xce97),
                    _ => (0xc56f, 0xc797),
                };
                assert_eq!(
                    GraphicsResources::default_context_sizes_for_boot(boot),
                    sizes
                );
                assert_eq!(GraphicsResources::golden_classes_for_boot(boot), classes);
                assert_eq!(MemoryKinds::for_existing_boot(boot), selected.memory_kinds);
                assert_eq!(selected.graphics.default_context_sizes, sizes);
                assert_eq!(selected.graphics.golden_classes, classes);
                assert_eq!(
                    selected.memory_kinds == MemoryKinds::GenericOnly,
                    arch == 0x1b
                );
                for mask in 0..8 {
                    let reported = [
                        if mask & 1 != 0 { 0x9_d800 } else { 0 },
                        if mask & 2 != 0 { 0x1234 } else { 0 },
                        if mask & 4 != 0 { 0x5678 } else { 0 },
                    ];
                    for headers in [false, true] {
                        let result = selected
                            .graphics
                            .resolve_context_sizes(reported, 64, headers);
                        assert_eq!(
                            GraphicsResources::context_sizes_for_boot(boot, reported, 64, headers),
                            result
                        );
                        assert_eq!(result.observed_mask, mask);
                        assert_eq!(
                            result.bytes,
                            [
                                if mask & 1 == 0 {
                                    sizes[0]
                                } else if headers {
                                    0xde000
                                } else {
                                    0x9_d800
                                },
                                if mask & 2 == 0 { sizes[1] } else { 0x1234 },
                                if mask & 4 == 0 { sizes[2] } else { 0x5678 },
                            ]
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn mixed_cards_use_independent_resource_providers() {
        let ada = ResourceProfile::for_existing_boot(BootId::decode(0, 0x19300000));
        let blackwell = ResourceProfile::for_existing_boot(BootId::decode(0, 0x1b200000));
        assert_eq!(
            ada.graphics.resolve_context_sizes([0; 3], 0, false).bytes[0],
            0x19_6000
        );
        assert_eq!(
            blackwell
                .graphics
                .resolve_context_sizes([0; 3], 0, false)
                .bytes[0],
            0x28_0000
        );
        assert_eq!(ada.memory_kinds, MemoryKinds::Existing);
        assert_eq!(blackwell.memory_kinds, MemoryKinds::GenericOnly);
        assert_eq!(
            ada.graphics
                .resolve_context_sizes([0x1000, 0, 0], 0, false)
                .observed_mask,
            1
        );
    }
}
