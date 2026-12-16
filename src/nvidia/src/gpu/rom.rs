//! Raw PROM acquisition subset of original `_nv059933rm`.
//! The GR/PMU reader also validates the descriptor chain for an extended final image.
use super::{
    legacy_hal::chip,
    registers::RegisterIo,
    rom_descriptors::{self, Descriptors, Walk},
    RuntimeVariant,
};
use nv_rs_abi::NvStatus;

pub const PROM_BASE: u32 = 0x0030_0000;
/// GV100 read bound: the VBIOS +0x158 value `_nv059975rm` (stock's initial image buffer size).
pub const GV100_MAX_BYTES: usize = 0x0008_0000;
/// GM107..GP108 read bound: the VBIOS +0x158 value `_nv059974rm` (stock's initial image buffer size).
///
/// Stock does not bound its PROM copy by this value: `_nv059933rm` grows the buffer to the end of
/// the last image found by the descriptor walk (on a Tesla P40 stock copied 0x45000 bytes). Here it
/// is only a conservative read bound until a per-chip read aperture is established; a read past it
/// is refused, never answered with other data.
pub const MAXWELL_PASCAL_MAX_BYTES: usize = 0x0004_0000;

/// Hard BAR0 NV_PROM_DATA limit, distinct from the stock initial capture size.
/// Only capture_gv100_vbios can request more than GV100_MAX_BYTES.
pub const GV100_VBIOS_CAPACITY: usize = super::inforom_spi::NV_PROM_WINDOW_BYTES;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CaptureError {
    Read(NvStatus),
    Layout(rom_descriptors::Error),
    Bounds,
}

/// Only retain the fields used by GR and PMU. Borrow the descriptor list
/// in place to avoid a bulk stack copy in the freestanding kernel build.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VbiosLayout {
    pub base: u32,
    pub expansion: u32,
    pub end: u32,
    pub last_extension: u32,
    pub count: usize,
}
impl VbiosLayout {
    fn from_list<const N: usize>(list: &Descriptors<N>) -> Result<Self, CaptureError> {
        let entries = list.entries();
        let last = entries.last().ok_or(CaptureError::Bounds)?;
        let end = last
            .relative_offset
            .checked_add(last.bytes)
            .ok_or(CaptureError::Bounds)?;
        let last_extension = last
            .relative_offset
            .checked_add(last.extension_offset)
            .ok_or(CaptureError::Bounds)?;
        let (expansion, base) = super::gr_level::vbios_expansion(
            entries
                .iter()
                .map(|e| (e.relative_offset, e.bytes, e.code_type)),
        );
        Ok(Self {
            base,
            expansion,
            end,
            last_extension,
            count: entries.len(),
        })
    }
}

/// Selected physical policy, not proof that PROM is the winning VBIOS source.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PromSelection {
    max_bytes: usize,
}
impl PromSelection {
    /// PF monolithic GM107..GP108 (chip HAL 0x18..0x22) and GV100 (chip HAL 0x23).
    /// Architecture/implementation must come from the owning GPU's admitted boot
    /// tuple, not a user request.
    ///
    /// For each of these chips `_nv006045rm` puts `_nv057325rm` (always true) in
    /// GPIO +0x198, `_nv006018rm` puts `_nv059939rm` in VBIOS +0x118, and the
    /// VBIOS +0x158 getter is `_nv059974rm` (0x40000) or, on GV100 only, `_nv059975rm` (0x80000).
    /// That value is stock's initial image buffer size, not a stock read limit; this selection
    /// uses it as a conservative read bound. `rom_selection_vectors.rs` records these.
    pub fn select(
        architecture: u32,
        implementation: u32,
        runtime: RuntimeVariant,
    ) -> Result<Self, NvStatus> {
        if runtime != RuntimeVariant::PfMonolithic {
            return Err(NvStatus::NOT_SUPPORTED);
        }
        let max_bytes = if architecture == 0x14 && implementation == 0 {
            GV100_MAX_BYTES
        } else if let (Ok(arch), Ok(imp)) =
            (u8::try_from(architecture), u8::try_from(implementation))
            && chip::profile_for_arch_impl(arch, imp).is_some()
        {
            MAXWELL_PASCAL_MAX_BYTES
        } else {
            return Err(NvStatus::NOT_SUPPORTED);
        };
        Ok(Self { max_bytes })
    }
    pub const fn max_bytes(self) -> usize {
        self.max_bytes
    }
    pub fn validate_length(self, bytes: usize) -> Result<(), NvStatus> {
        if bytes == 0 {
            return Err(NvStatus(0x57));
        }
        if bytes > self.max_bytes || !bytes.is_multiple_of(4) {
            return Err(NvStatus::NOT_SUPPORTED);
        }
        Ok(())
    }
    /// Copy a complete aligned prefix. The original has separate byte-tail
    /// accessors; this subset rejects tails rather than substitute wider MMIO.
    /// The destination may be partially changed on failure and must not be
    /// published. Caller owns lifetime and the GPU operation lock throughout.
    pub fn capture<I: RegisterIo>(
        self,
        io: &mut I,
        destination: &mut [u8],
    ) -> Result<(), NvStatus> {
        self.capture_range(io, 0, destination)
    }
    pub fn validate_range(self, offset: u32, bytes: usize) -> Result<(), NvStatus> {
        self.validate_length(bytes)?;
        if offset & 3 != 0
            || (offset as usize)
                .checked_add(bytes)
                .is_none_or(|end| end > self.max_bytes)
        {
            return Err(NvStatus::NOT_SUPPORTED);
        }
        Ok(())
    }
    /// Aligned range in the admitted physical PROM aperture. The KernelBif shadow
    /// (+0x228 `_nv039154rm`, 0x88000..0x89000 on every admitted chip) cannot
    /// intercept these addresses.
    pub fn capture_range<I: RegisterIo>(
        self,
        io: &mut I,
        offset: u32,
        destination: &mut [u8],
    ) -> Result<(), NvStatus> {
        self.validate_range(offset, destination.len())?;
        Self::copy_aligned(io, offset, destination)
    }

    /// Copy the normal GV100 prefix first. Certain 16 GiB boards have a final
    /// 0x70 image whose ISBN lies outside that prefix. Require a well-formed
    /// terminal header before extending the read, then run the stock parser
    /// over the complete snapshot. Never change the PROM window or bank.
    #[inline(never)]
    pub fn capture_gv100_vbios<'a, const N: usize>(
        self,
        io: &mut impl RegisterIo,
        buf: &'a mut [u8],
    ) -> Result<(&'a [u8], VbiosLayout), CaptureError> {
        if self.max_bytes != GV100_MAX_BYTES {
            return Err(CaptureError::Bounds);
        }
        let prefix = buf.get_mut(..GV100_MAX_BYTES).ok_or(CaptureError::Bounds)?;
        self.capture(io, prefix).map_err(CaptureError::Read)?;
        let end = match &rom_descriptors::walk_gv100::<N>(prefix, true) {
            Ok(Walk::Complete(list)) => {
                return Ok((&buf[..GV100_MAX_BYTES], VbiosLayout::from_list(list)?))
            }
            Ok(Walk::Tail(end)) => *end,
            Err(e) => return Err(CaptureError::Layout(*e)),
        };
        if end > GV100_VBIOS_CAPACITY || !end.is_multiple_of(4) {
            return Err(CaptureError::Bounds);
        }
        let image = buf.get_mut(..end).ok_or(CaptureError::Bounds)?;
        Self::copy_aligned(io, GV100_MAX_BYTES as u32, &mut image[GV100_MAX_BYTES..])
            .map_err(CaptureError::Read)?;
        let layout = match &rom_descriptors::walk_gv100::<N>(image, false) {
            Ok(Walk::Complete(list)) => VbiosLayout::from_list(list)?,
            Ok(Walk::Tail(_)) => return Err(CaptureError::Bounds),
            Err(e) => return Err(CaptureError::Layout(*e)),
        };
        if layout.end as usize != end {
            return Err(CaptureError::Bounds);
        }
        Ok((image, layout))
    }

    fn copy_aligned(
        io: &mut impl RegisterIo,
        offset: u32,
        destination: &mut [u8],
    ) -> Result<(), NvStatus> {
        for (index, chunk) in destination.as_chunks_mut::<4>().0.iter_mut().enumerate() {
            let value = io.read32(PROM_BASE + offset + (index as u32) * 4)?;
            chunk.copy_from_slice(&value.to_le_bytes());
        }
        Ok(())
    }
}

#[cfg(test)]
#[path = "gv100_vbios_tail_tests.rs"]
mod gv100_vbios_tail_tests;

#[cfg(test)]
mod tests {
    use super::*;
    struct PromSelectionCase {
        hal: u32,
        access: [bool; 5],
        access_fn: &'static str,
        capacity: u32,
        capacity_fn: &'static str,
        lookup_fn: &'static str,
        shadow: (u32, u32),
        shadow_fn: &'static str,
    }
    include!("rom_selection_vectors.rs");
    /// Boot tuple of a chip HAL index (GV100 0x23 from `gpu_arch`, others from `legacy_hal`).
    fn boot_tuple(hal: u32) -> (u32, u32) {
        if hal == 0x23 {
            return (0x14, 0);
        }
        let profile = chip::profile_for_hal_index(hal).unwrap();
        (profile.arch.into(), profile.impl_id.into())
    }
    #[test]
    fn selection_matches_original_hal_bindings_for_every_pre_gsp_chip() {
        assert_eq!(PROM_SELECTION_CASES.len(), 12);
        for case in PROM_SELECTION_CASES {
            let (architecture, implementation) = boot_tuple(case.hal);
            let source =
                PromSelection::select(architecture, implementation, RuntimeVariant::PfMonolithic)
                    .unwrap();
            assert_eq!(
                source.max_bytes(),
                case.capacity as usize,
                "{:#x}",
                case.hal
            );
            // The original predicate refuses no offset on these chips. The only bound here is
            // the +0x158 value, which is narrower than stock (stock's copy can go past it).
            assert_eq!(case.access, [true; PROM_ACCESS_OFFSETS.len()]);
            assert_eq!(case.access_fn, "_nv057325rm");
            // `rom_prom::Reader::lookup_base` is the port of this callback.
            assert_eq!(case.lookup_fn, "_nv059939rm");
            let shadow_end = case.shadow.0 + case.shadow.1;
            assert!(
                shadow_end <= PROM_BASE,
                "{} {:#x}",
                case.shadow_fn,
                case.hal
            );
            let gv100 = case.hal == 0x23;
            assert_eq!(case.capacity_fn == "_nv059975rm", gv100);
            for runtime in [RuntimeVariant::Vf, RuntimeVariant::PfKernelOnly] {
                assert!(PromSelection::select(architecture, implementation, runtime).is_err());
            }
        }
    }
    #[test]
    fn chips_outside_the_recorded_hal_indexes_are_not_admitted() {
        let pf = RuntimeVariant::PfMonolithic;
        // GK110, GM20B, GP10B, Turing TU102, an impl outside the GM107 profile, and
        // values that would alias a profile if truncated to u8.
        for (architecture, implementation) in [
            (0x10, 0),
            (0x12, 0xb),
            (0x13, 0xb),
            (0x16, 2),
            (0x11, 0),
            (0x111, 7),
            (0x11, 0x107),
        ] {
            assert_eq!(
                PromSelection::select(architecture, implementation, pf),
                Err(NvStatus::NOT_SUPPORTED),
                "{architecture:#x}/{implementation:#x}"
            );
        }
    }
    struct Io {
        reads: usize,
        fail: Option<usize>,
    }
    impl RegisterIo for Io {
        fn read32(&mut self, offset: u32) -> Result<u32, NvStatus> {
            assert_eq!(offset, PROM_BASE + self.reads as u32 * 4);
            self.reads += 1;
            if self.fail == Some(self.reads) {
                return Err(NvStatus(0x40));
            }
            Ok(offset ^ 0x1234_5678)
        }
        fn write32(&mut self, _: u32, _: u32) -> Result<(), NvStatus> {
            panic!("ROM capture cannot write registers")
        }
    }
    #[test]
    fn source_requires_actual_supported_physical_policy() {
        for runtime in [RuntimeVariant::Vf, RuntimeVariant::PfKernelOnly] {
            assert!(PromSelection::select(0x14, 0, runtime).is_err());
        }
        assert!(PromSelection::select(0x14, 1, RuntimeVariant::PfMonolithic).is_err());
        assert!(PromSelection::select(0x15, 0, RuntimeVariant::PfMonolithic).is_err());
    }
    #[test]
    fn aligned_capture_and_failure_are_explicit() {
        let source = PromSelection::select(0x14, 0, RuntimeVariant::PfMonolithic).unwrap();
        let mut io = Io {
            reads: 0,
            fail: None,
        };
        let mut bytes = [0; 12];
        source.capture(&mut io, &mut bytes).unwrap();
        assert_eq!(io.reads, 3);
        assert_eq!(&bytes[..4], &(PROM_BASE ^ 0x1234_5678).to_le_bytes());
        io.reads = 0;
        io.fail = Some(2);
        assert_eq!(source.capture(&mut io, &mut bytes), Err(NvStatus(0x40)));
        assert_eq!(io.reads, 2);
    }
    #[test]
    fn empty_large_and_byte_tails_do_not_access_hardware() {
        let source = PromSelection::select(0x14, 0, RuntimeVariant::PfMonolithic).unwrap();
        assert_eq!(source.max_bytes(), 0x80000);
        assert_eq!(source.validate_length(0), Err(NvStatus(0x57)));
        assert!(source.validate_length(0x80004).is_err());
        let mut io = Io {
            reads: 0,
            fail: None,
        };
        assert!(source.capture(&mut io, &mut [0; 3]).is_err());
        assert_eq!(io.reads, 0);
        assert!(source.validate_length(0x80000).is_ok());
    }
}
