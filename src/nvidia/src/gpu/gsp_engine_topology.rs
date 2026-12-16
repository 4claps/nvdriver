//! Borrow the live owner's engine observations; never infer a runlist from
//! architecture identity. Keep the existing class-list and UVM projections
//! distinct from the stricter work-submit path.
use super::chip_arch::{ArchFamily, BootId};
use super::class_list_gmc::Engines;
use super::ga10x_gsp::nv2080_to_rm_engine_type;

/// A provider defines the exact translation for its engine namespace.
/// No generation fallback is implied for unknown identifiers.
pub trait EngineMapping {
    fn rm_slot(&self, client_engine: u32) -> Option<usize>;
}

#[derive(Clone, Copy)]
pub struct ExistingEngineMapping;

impl EngineMapping for ExistingEngineMapping {
    #[inline]
    fn rm_slot(&self, client_engine: u32) -> Option<usize> {
        nv2080_to_rm_engine_type(client_engine)
    }
}

#[derive(Clone, Copy)]
pub struct EngineTopology<'a, M = ExistingEngineMapping> {
    runlists: &'a [u8],
    valid: &'a [bool],
    caps: &'a [u32],
    mapping: M,
}

impl<'a> EngineTopology<'a> {
    /// Existing firmware layout and namespace. Preserve its exact projections.
    pub const fn new(runlists: &'a [u8; 64], valid: &'a [bool; 64], caps: &'a [u32; 3]) -> Self {
        Self {
            runlists,
            valid,
            caps,
            mapping: ExistingEngineMapping,
        }
    }

    /// Historical UVM registration projection. It did not require the validity
    /// bit and defaulted an unknown client engine to GR0. Preserve that ABI
    /// only for the existing namespace.
    pub fn uvm_runlist(&self, client_engine: u32) -> u32 {
        let rm = nv2080_to_rm_engine_type(client_engine).unwrap_or(1);
        u32::from(self.runlists.get(rm).copied().unwrap_or(0))
    }
}

impl<'a, M: EngineMapping> EngineTopology<'a, M> {
    /// A future provider can supply a different namespace and report dimensions
    /// without changing the existing adapter. The provider owns format validation;
    /// mismatched runlist and validity storage is never accepted.
    pub fn with_mapping(
        runlists: &'a [u8],
        valid: &'a [bool],
        caps: &'a [u32],
        mapping: M,
    ) -> Option<Self> {
        if runlists.len() != valid.len() {
            return None;
        }
        Some(Self {
            runlists,
            valid,
            caps,
            mapping,
        })
    }

    /// Zero is a valid observed runlist, distinct from an unreported slot.
    pub fn observed_runlist(&self, client_engine: u32) -> Option<u8> {
        let rm = self.mapping.rm_slot(client_engine)?;
        if self.valid.get(rm).copied().unwrap_or(false) {
            self.runlists.get(rm).copied()
        } else {
            None
        }
    }

    /// Raw capability-report index, not a client engine identifier.
    /// Distinguish a clear bit from an index outside the supplied report.
    pub fn reported_capability(&self, index: u32) -> Option<bool> {
        self.caps
            .get((index / 32) as usize)
            .map(|w| w >> (index % 32) & 1 != 0)
    }

    pub fn work_submit_token(
        &self,
        policy: DoorbellPolicy,
        client_engine: u32,
        chid: u32,
    ) -> Option<u32> {
        let runlist = self.observed_runlist(client_engine)?;
        Some(policy.encode(runlist, chid))
    }
}

impl Engines for EngineTopology<'_> {
    fn in_fifo(&self, engine_type: u32) -> bool {
        // Existing GMC class database projection indexes the reported FIFO
        // slots directly. Do not silently replace it with the RM translation.
        self.valid
            .get(engine_type as usize)
            .copied()
            .unwrap_or(false)
    }

    fn in_caps(&self, engine_type: u32) -> bool {
        self.reported_capability(engine_type).unwrap_or(false)
    }
}

/// Reusable submission interface, independent of the reported runlist.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DoorbellPolicy {
    Legacy,
    Runlist,
}

impl DoorbellPolicy {
    pub const fn for_existing_boot(boot: BootId) -> Self {
        if matches!(boot.arch_family(), Some(ArchFamily::Blackwell2)) {
            Self::Runlist
        } else {
            Self::Legacy
        }
    }

    pub const fn encode(self, runlist: u8, chid: u32) -> u32 {
        ((matches!(self, Self::Runlist) as u32) << 30) | ((runlist as u32) << 16) | (chid & 0xfff)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_engine_types_preserve_distinct_existing_projections() {
        for seed in 0..64 {
            let runlists = core::array::from_fn(|i| (i * 17 + seed) as u8);
            let valid = core::array::from_fn(|i| (i + seed) % 3 != 0);
            let caps = [0xaabb_1234, 0x8000_0001, 0x5555_aaaa];
            let t = EngineTopology::new(&runlists, &valid, &caps);
            for client in 0..=256u32 {
                let expected = nv2080_to_rm_engine_type(client).and_then(|i| {
                    if i < 64 && valid[i] {
                        Some(runlists[i])
                    } else {
                        None
                    }
                });
                assert_eq!(t.observed_runlist(client), expected);
                let old_index = nv2080_to_rm_engine_type(client).unwrap_or(1);
                assert_eq!(
                    t.uvm_runlist(client),
                    if old_index < 64 {
                        u32::from(runlists[old_index])
                    } else {
                        0
                    }
                );
                assert_eq!(t.in_fifo(client), client < 64 && valid[client as usize]);
                assert_eq!(
                    t.in_caps(client),
                    client < 96 && caps[(client / 32) as usize] >> (client % 32) & 1 != 0
                );
                for policy in [DoorbellPolicy::Legacy, DoorbellPolicy::Runlist] {
                    for chid in [0, 1, 0xfff, 0x1000, u32::MAX] {
                        assert_eq!(
                            t.work_submit_token(policy, client, chid),
                            expected.map(|rl| u32::from(policy == DoorbellPolicy::Runlist) << 30
                                | u32::from(rl) << 16
                                | (chid & 0xfff))
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn independent_extension_namespace_and_larger_reports() {
        struct Extension;
        impl EngineMapping for Extension {
            fn rm_slot(&self, client: u32) -> Option<usize> {
                match client {
                    0x1000 => Some(96),
                    0x1001 => Some(127),
                    _ => None,
                }
            }
        }
        let mut runlists = [0; 128];
        runlists[96] = 73;
        let mut valid = [false; 128];
        valid[96] = true;
        valid[127] = true;
        let caps = [0, 0, 0, 1 << 31];
        let ext = EngineTopology::with_mapping(&runlists, &valid, &caps, Extension).unwrap();
        assert_eq!(ext.observed_runlist(0x1000), Some(73));
        assert_eq!(ext.observed_runlist(0x1001), Some(0));
        assert_eq!(ext.observed_runlist(1), None);
        assert_eq!(ext.reported_capability(127), Some(true));
        assert_eq!(ext.reported_capability(126), Some(false));
        assert_eq!(ext.reported_capability(128), None);
        assert_eq!(
            ext.work_submit_token(DoorbellPolicy::Runlist, 0x1000, 7),
            Some(0x4049_0007)
        );
        assert!(EngineTopology::with_mapping(&runlists, &valid[..127], &caps, Extension).is_none());
        let old = EngineTopology::new(&[0; 64], &[false; 64], &[0; 3]);
        assert_eq!(old.observed_runlist(0x1000), None);
        assert_eq!(old.reported_capability(127), None);
    }

    #[test]
    fn independent_cards_distinguish_zero_from_absent() {
        let runlists = [0; 64];
        let mut valid = [false; 64];
        valid[1] = true;
        let a = EngineTopology::new(&runlists, &valid, &[2, 0, 0]);
        let b = EngineTopology::new(&runlists, &[false; 64], &[0; 3]);
        assert_eq!(a.observed_runlist(1), Some(0));
        assert_eq!(b.observed_runlist(1), None);
        assert_eq!(
            a.work_submit_token(DoorbellPolicy::Runlist, 1, 7),
            Some(0x4000_0007)
        );
        assert_eq!(b.work_submit_token(DoorbellPolicy::Runlist, 1, 7), None);
        for arch in 0..64 {
            for implementation in 0..16 {
                let boot = BootId::decode(0, arch << 24 | implementation << 20);
                assert_eq!(
                    DoorbellPolicy::for_existing_boot(boot) == DoorbellPolicy::Runlist,
                    arch == 0x1b
                );
            }
        }
    }
}
