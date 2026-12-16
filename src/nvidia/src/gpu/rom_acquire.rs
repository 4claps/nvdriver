//! Actual GV100 supplied-image source prefix of059933; other source services
//! are explicit resumable dependencies, never fabricated winning candidates.
use super::{
    registers::RegisterIo, rom_cache::Storage, rom_dcb_factory::Gv100PfFactory, rom_descriptors,
    rom_source, rom_tail, rom_validate::SafetyError,
};
use nv_rs_abi::NvStatus;
pub const ACQUISITION_BYTES: usize = 0x80000;
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Policy {
    pub pmu_present: bool,
    pub image_already_owned: bool,
    pub platform_994: bool,
    pub legacy_90f: bool,
    pub platform_991: bool,
    pub vbios_2c5: bool,
    pub platform_92b: bool,
    pub vbios_2c7: bool,
    pub skip_prom_6bdd: bool,
    pub packed_pci: u32,
}
pub struct State<const N: usize> {
    pub source: rom_source::State,
    pub tail: rom_tail::State<N>,
    /// Original sourcebyteFDC and eight88-byte source diagnostics (FE0..1248).
    pub diagnostics: [u8; 0x270],
}
impl<const N: usize> Default for State<N> {
    fn default() -> Self {
        Self {
            source: rom_source::State::default(),
            tail: rom_tail::State::default(),
            diagnostics: [0; 0x270],
        }
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Next {
    RegistryBlob,
    GpuDescriptorParse,
    CacheLookup,
    Prom,
    LegacyPhysical,
    /// Originallocalflag55 retains a supplied or copied-cache candidate.
    Acpi {
        supplied_fallback: bool,
    },
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    Source(rom_source::Error),
    Bounds(SafetyError),
    DescriptorCapacity,
    StorageBounds,
    InvalidContinuation,
    Prom(super::rom_prom::Error),
    Acpi(super::rom_acpi::Error),
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Decision {
    AlreadyOwned,
    Status(NvStatus),
    Need(Next),
    Selected,
    Safety(Error),
}
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Observed {
    pub prehook_executed: bool,
    pub normalize: Option<NvStatus>,
    pub parse: Option<NvStatus>,
    pub replacement: Option<NvStatus>,
    pub primary_visible: bool,
    pub cache_lookup: Option<NvStatus>,
    pub cache_checksum_valid: Option<bool>,
    pub registry_query: Option<NvStatus>,
    pub prom_parse: Option<NvStatus>,
    pub prom_validation: Option<NvStatus>,
    pub acpi: Option<NvStatus>,
}
/// Own storage context and allocation together, including paused/failing paths.
pub struct Temporary<S: Storage> {
    storage: S,
    buffer: Option<S::Buffer>,
    bytes: usize,
    source: u8,
}
impl<S: Storage> Temporary<S> {
    fn new(mut storage: S, bytes: usize) -> Result<Self, ErrorOrMemory> {
        let buffer = storage.allocate(bytes).map_err(|_| ErrorOrMemory::Memory)?;
        if buffer.as_ref().len() != bytes {
            storage.free(buffer);
            return Err(ErrorOrMemory::Safety);
        }
        Ok(Self {
            storage,
            buffer: Some(buffer),
            bytes: 0,
            source: 0,
        })
    }
    fn reallocate(&mut self, bytes: usize) -> Result<(), ErrorOrMemory> {
        if let Some(buffer) = self.buffer.take() {
            self.storage.free(buffer);
        }
        self.bytes = 0;
        let buffer = self
            .storage
            .allocate(bytes)
            .map_err(|_| ErrorOrMemory::Memory)?;
        if buffer.as_ref().len() != bytes {
            self.storage.free(buffer);
            return Err(ErrorOrMemory::Safety);
        }
        self.buffer = Some(buffer);
        Ok(())
    }
    pub const fn source_id(&self) -> u8 {
        self.source
    }
    pub fn bytes(&self) -> Option<&[u8]> {
        self.buffer
            .as_ref()
            .and_then(|b| b.as_ref().get(..self.bytes))
    }
    pub fn capacity(&self) -> usize {
        self.buffer.as_ref().map_or(0, |b| b.as_ref().len())
    }
    pub fn with_backing<T>(&mut self, apply: impl FnOnce(&mut [u8], &mut usize) -> T) -> Option<T> {
        let b = self.buffer.as_mut()?;
        Some(apply(b.as_mut(), &mut self.bytes))
    }
}
impl<S: Storage> Drop for Temporary<S> {
    fn drop(&mut self) {
        if let Some(b) = self.buffer.take() {
            self.storage.free(b);
        }
    }
}
enum ErrorOrMemory {
    Memory,
    Safety,
}
/// Can be constructed only by the actual prefix after all required conditions
/// on this path have succeeded. A paused raw Temporary cannot manufacture it.
pub struct Selected<S: Storage> {
    temporary: Temporary<S>,
}
impl<S: Storage> Selected<S> {
    pub fn into_temporary(self) -> Temporary<S> {
        self.temporary
    }
}
pub struct Attempt<S: Storage> {
    decision: Decision,
    temporary: Option<Temporary<S>>,
    observed: Observed,
    policy: Policy,
    factory: Gv100PfFactory,
    gpu929: u8,
    prom_gate: bool,
    prom_deferred: bool,
}
impl<S: Storage> Attempt<S> {
    pub const fn decision(&self) -> Decision {
        self.decision
    }
    pub const fn observed(&self) -> Observed {
        self.observed
    }
    pub fn temporary(&self) -> Option<&Temporary<S>> {
        self.temporary.as_ref()
    }
    pub fn into_selected(mut self) -> Result<Selected<S>, Self> {
        if self.decision == Decision::Selected {
            Ok(Selected {
                temporary: self.temporary.take().unwrap(),
            })
        } else {
            Err(self)
        }
    }
}
/// Executes the actual supported provided-image path, with real unresolved
/// source leaves returned as Need. Policy/factory/source metadata must describe
/// the actual owning graph. PMUprehook300 is exact052404 NV_OK on this binding,
/// not a default for other chips or other PMUHALs. No GPU readiness is implied.
#[allow(clippy::too_many_arguments)]
pub fn supplied<const N: usize, S: Storage, B: RegisterIo, D: RegisterIo>(
    binding: rom_source::Selection,
    factory: Gv100PfFactory,
    policy: Policy,
    state: &mut State<N>,
    provided: Option<&[u8]>,
    storage: S,
    boot: &mut B,
    display: Option<rom_source::Display<'_, D>>,
) -> Attempt<S> {
    let mut result = Attempt {
        decision: Decision::Status(NvStatus::OK),
        temporary: None,
        observed: Observed {
            prehook_executed: policy.pmu_present,
            ..Observed::default()
        },
        policy,
        factory,
        gpu929: state.source.gpu_929,
        prom_gate: true,
        prom_deferred: false,
    };
    // Actual capacitygetter059975 precedes diagnostics and prehook. Pmu300
    // selected052404 is pure NV_OK; early-owned return still resets diagnostics.
    state.diagnostics.fill(0);
    for i in 0..8 {
        state.diagnostics[4 + i * 0x58] = 0x34;
    }
    state.tail.descriptor_diagnostic_1248 = 0x34;
    if policy.image_already_owned {
        result.observed.primary_visible = true;
        result.decision = Decision::AlreadyOwned;
        return result;
    }
    if let Err(e) = rom_source::initialize(binding, &mut state.source, boot, display) {
        result.decision = Decision::Safety(Error::Source(e));
        return result;
    }
    result.gpu929 = state.source.gpu_929;
    let temporary = match Temporary::new(storage, ACQUISITION_BYTES) {
        Ok(v) => v,
        Err(ErrorOrMemory::Memory) => {
            state.tail.fd8 = 5;
            result.decision = Decision::Status(NvStatus(0x51));
            return result;
        }
        Err(ErrorOrMemory::Safety) => {
            result.decision = Decision::Safety(Error::StorageBounds);
            return result;
        }
    };
    result.temporary = Some(temporary);
    // In actual994 mode the registry firmware read has priority over provided
    // bytes. Selected GV100 platform2b0 is originalfalse, not a supplied image.
    if policy.platform_994 {
        result.decision = Decision::Need(Next::RegistryBlob);
        return result;
    }
    let Some(provided) = provided.filter(|p| !p.is_empty()) else {
        // ActualGV100288=059908 returnsNV56; conditional GPUdescriptor parse
        // must run before cache lookup, and is not replaced by CPU parsing.
        result.decision = Decision::Need(if policy.vbios_2c7 {
            Next::GpuDescriptorParse
        } else {
            Next::CacheLookup
        });
        return result;
    };
    if provided.len() > u32::MAX as usize {
        result.decision = Decision::Safety(Error::Bounds(SafetyError::Bounds));
        return result;
    }
    let temporary = result.temporary.as_mut().unwrap();
    if provided.len() > ACQUISITION_BYTES {
        if let Err(e) = temporary.reallocate(provided.len()) {
            result.temporary = None;
            result.decision = match e {
                ErrorOrMemory::Memory => {
                    state.tail.fd8 = 5;
                    Decision::Status(NvStatus(0x51))
                }
                ErrorOrMemory::Safety => Decision::Safety(Error::StorageBounds),
            };
            return result;
        }
    }
    let data = temporary.buffer.as_mut().unwrap().as_mut();
    if data.len() < provided.len() {
        result.decision = Decision::Safety(Error::StorageBounds);
        return result;
    }
    data[..provided.len()].copy_from_slice(provided);
    temporary.bytes = provided.len();
    state.diagnostics[0] = 3;
    temporary.source = 3;
    result.observed.primary_visible = true;
    let normalized = match rom_descriptors::normalize_prefix(&mut data[..temporary.bytes]) {
        Ok(v) => v,
        Err(e) => {
            result.decision = Decision::Safety(Error::Bounds(e));
            return result;
        }
    };
    // Preliminary016399 updates VBIOS+2f0 but not the constructor's local
    // supplied length. The final063cd770 tail restores that original length;
    // retain it here, including the zeroed vacated prefix tail.
    result.observed.normalize = Some(normalized.status);
    let _parsed_ok = if state.tail.descriptors.is_some() {
        result.observed.parse = Some(NvStatus::OK);
        true
    } else {
        match rom_descriptors::parse_owned_gv100(&data[..normalized.bytes]) {
            Ok(v) => {
                state.tail.descriptors = Some(v);
                result.observed.parse = Some(NvStatus::OK);
                true
            }
            Err(rom_descriptors::Error::InvalidData(d)) => {
                state.tail.descriptor_diagnostic_1248 = d;
                state.diagnostics[0x26c] = d;
                result.observed.parse = Some(NvStatus(0x25));
                result.observed.primary_visible = false;
                false
            }
            Err(rom_descriptors::Error::Safety(e)) => {
                result.decision = Decision::Safety(Error::Bounds(e));
                return result;
            }
            Err(rom_descriptors::Error::Capacity) => {
                result.decision = Decision::Safety(Error::DescriptorCapacity);
                return result;
            }
        }
    };
    let force_gate = policy.platform_991 || policy.vbios_2c5 || state.source.gpu_929 != 0;
    // Original localflag55 is set1 regardless of the parser status. It is
    // supplied fallback presence, not validation success. The parser failure
    // still clears the object's current primary pointer/length (observed).
    if policy.legacy_90f && !force_gate {
        result.decision = Decision::Selected;
        return result;
    }
    let gate = match factory.verify_replacement(
        &data[..temporary.bytes],
        policy.packed_pci,
        policy.platform_92b,
        &mut state.tail.patch,
    ) {
        Ok(v) => v,
        Err(e) => {
            result.decision = Decision::Safety(Error::Bounds(e));
            return result;
        }
    };
    result.observed.replacement = Some(gate);
    result.decision = if gate == NvStatus::OK {
        Decision::Selected
    } else {
        Decision::Need(Next::Acpi {
            supplied_fallback: true,
        })
    };
    result
}
impl<S: Storage> Attempt<S> {
    /// Resume only the actual NeedProm branch. GPIO ownership and selected
    /// KernelBif/physical RegisterIo route must be established by the owning
    /// factory. GPU921 is its actual descriptor-parser bypass byte.
    pub fn resume_prom<const N: usize, I: RegisterIo>(
        &mut self,
        state: &mut State<N>,
        selection: super::rom::PromSelection,
        gpu921: bool,
        io: &mut I,
    ) -> Result<Decision, Error> {
        if self.decision != Decision::Need(Next::Prom) {
            return Err(Error::InvalidContinuation);
        }
        let result = self.prom_stage(state, selection, gpu921, io);
        if let Err(error) = result {
            self.decision = Decision::Safety(error);
        }
        result
    }
    fn prom_stage<const N: usize, I: RegisterIo>(
        &mut self,
        state: &mut State<N>,
        selection: super::rom::PromSelection,
        gpu921: bool,
        io: &mut I,
    ) -> Result<Decision, Error> {
        if !gpu921 && state.tail.descriptors.is_none() {
            let parse = super::rom_prom::Reader::new(selection, io).descriptors();
            match parse {
                Ok(list) => {
                    state.tail.descriptors = Some(list);
                    self.observed.prom_parse = Some(NvStatus::OK);
                }
                Err(super::rom_prom::Error::InvalidData(d)) => {
                    state.tail.descriptor_diagnostic_1248 = d;
                    self.observed.prom_parse = Some(NvStatus(0x25));
                }
                Err(error) => return Err(Error::Prom(error)),
            }
        } else {
            self.observed.prom_parse = Some(NvStatus::OK);
        }
        let temporary = self.temporary.as_mut().ok_or(Error::InvalidContinuation)?;
        let bytes = if let Some(last) = state
            .tail
            .descriptors
            .as_ref()
            .and_then(|list| list.entries().last())
        {
            last.relative_offset
                .checked_add(last.bytes)
                .ok_or(Error::Prom(super::rom_prom::Error::Bounds))? as usize
        } else {
            temporary.capacity()
        };
        // Original dynamically grows the buffer. This admitted physical path
        // retains its documented aperture bound; no partial widening/byte tail.
        if bytes != 0 {
            selection
                .validate_length(bytes)
                .map_err(|s| Error::Prom(super::rom_prom::Error::Unsupported(s)))?;
        }
        if bytes > temporary.capacity() {
            match temporary.reallocate(bytes) {
                Ok(()) => {}
                Err(ErrorOrMemory::Memory) => {
                    state.tail.fd8 = 5;
                    self.decision = Decision::Status(NvStatus(0x51));
                    return Ok(self.decision);
                }
                Err(ErrorOrMemory::Safety) => return Err(Error::StorageBounds),
            }
        }
        temporary.bytes = bytes;
        if bytes == 0 {
            state.diagnostics[0x10c] = 0x21;
            return Ok(self.prom_failed(state));
        }
        let base = super::rom_prom::Reader::new(selection, io)
            .copy_base()
            .map_err(Error::Prom)?;
        let Some(base) = base else {
            return Ok(self.prom_failed(state));
        };
        let data = temporary
            .buffer
            .as_mut()
            .ok_or(Error::StorageBounds)?
            .as_mut();
        let target = data.get_mut(..bytes).ok_or(Error::StorageBounds)?;
        selection
            .validate_range(base, bytes)
            .map_err(|s| Error::Prom(super::rom_prom::Error::Unsupported(s)))?;
        selection
            .capture_range(io, base, target)
            .map_err(|s| Error::Prom(super::rom_prom::Error::Io(s)))?;
        let diagnostics = state.diagnostics[0x10c..0x164]
            .try_into()
            .map_err(|_| Error::StorageBounds)?;
        let validation = super::rom_validate::validate(
            target,
            self.policy.packed_pci,
            0x21,
            self.policy.platform_92b,
            diagnostics,
        )
        .map_err(Error::Bounds)?;
        self.observed.prom_validation = Some(validation.status);
        state.diagnostics[0x10c..0x164].copy_from_slice(&validation.diagnostics);
        if validation.status != NvStatus::OK {
            return Ok(self.prom_failed(state));
        }
        temporary.source = 7;
        state.diagnostics[0] = 7;
        state.diagnostics[0x10c] = 0;
        if !self.prom_gate {
            self.decision = Decision::Selected;
            return Ok(self.decision);
        }
        let gate = self
            .factory
            .verify_replacement(
                target,
                self.policy.packed_pci,
                self.policy.platform_92b,
                &mut state.tail.patch,
            )
            .map_err(Error::Bounds)?;
        self.observed.replacement = Some(gate);
        self.decision = if gate == NvStatus::OK {
            Decision::Selected
        } else {
            Decision::Need(Next::Acpi {
                supplied_fallback: true,
            })
        };
        Ok(self.decision)
    }
    fn prom_failed<const N: usize>(&mut self, state: &mut State<N>) -> Decision {
        self.decision = if self.prom_gate {
            Decision::Need(Next::Acpi {
                supplied_fallback: false,
            })
        } else if self.policy.legacy_90f {
            Decision::Need(Next::LegacyPhysical)
        } else {
            Decision::Status(NvStatus(0xffff))
        };
        if matches!(self.decision, Decision::Status(_)) {
            self.temporary = None;
            state.tail.size_124c = 0;
            state.tail.primary_1250 = 0;
        }
        self.decision
    }
    /// Actual000306/049576 source, only at its private ACPI priority point.
    /// Timeout services are this constructor's GPU1e08/default policy.
    pub fn resume_acpi<const N: usize, R: super::rom_acpi::Read, T: super::timeout::Io>(
        &mut self,
        state: &mut State<N>,
        reader: &mut R,
        session: &mut super::timeout::Session,
        time: &mut T,
    ) -> Result<Decision, Error> {
        let Decision::Need(Next::Acpi { supplied_fallback }) = self.decision else {
            return Err(Error::InvalidContinuation);
        };
        let temporary = self.temporary.as_mut().ok_or(Error::InvalidContinuation)?;
        let primary = self.observed.primary_visible.then_some(temporary.bytes);
        let mut declared = ACQUISITION_BYTES;
        let mut diagnostics = state.diagnostics[0x164..0x1bc]
            .try_into()
            .map_err(|_| Error::StorageBounds)?;
        let result = super::rom_acpi::acquire(
            &mut temporary.storage,
            &mut temporary.buffer,
            &mut declared,
            primary,
            self.policy.packed_pci,
            self.policy.platform_92b,
            &mut diagnostics,
            reader,
            session,
            time,
        );
        state.diagnostics[0x164..0x1bc].copy_from_slice(&diagnostics);
        temporary.bytes = declared;
        let status = match result {
            Ok(status) => status,
            Err(error) => {
                let error = Error::Acpi(error);
                self.decision = Decision::Safety(error);
                return Err(error);
            }
        };
        self.observed.acpi = Some(status);
        if status == NvStatus::OK {
            self.observed.primary_visible = true;
            if state.tail.descriptors.is_none() {
                let bytes = temporary.bytes().ok_or(Error::StorageBounds)?;
                match rom_descriptors::parse_owned_gv100(bytes) {
                    Ok(list) => state.tail.descriptors = Some(list),
                    Err(rom_descriptors::Error::InvalidData(d)) => {
                        state.tail.descriptor_diagnostic_1248 = d
                    }
                    Err(rom_descriptors::Error::Safety(e)) => {
                        let error = Error::Bounds(e);
                        self.decision = Decision::Safety(error);
                        return Err(error);
                    }
                    Err(rom_descriptors::Error::Capacity) => {
                        self.decision = Decision::Safety(Error::DescriptorCapacity);
                        return Err(Error::DescriptorCapacity);
                    }
                }
            }
            temporary.source = 6;
            state.diagnostics[0] = 6;
            state.diagnostics[0x164] = 0;
            self.decision = Decision::Selected;
        } else if self.prom_deferred {
            self.prom_deferred = false;
            self.prom_gate = false;
            self.decision = Decision::Need(Next::Prom);
        } else if supplied_fallback {
            self.decision = Decision::Selected;
        } else if self.policy.legacy_90f {
            self.decision = Decision::Need(Next::LegacyPhysical);
        } else {
            self.temporary = None;
            state.tail.size_124c = 0;
            state.tail.primary_1250 = 0;
            self.decision = Decision::Status(NvStatus(0xffff));
        }
        Ok(self.decision)
    }
    /// Resume the exact cache-source branch. Lookup borrows the actual shared
    /// cache without acquiring a reference; copied source storage remains ours.
    /// owner_key is the owning GPU+d70 association, not a requested image ID.
    pub fn resume_cache<const N: usize, T: Storage>(
        &mut self,
        state: &mut State<N>,
        cache: &super::rom_cache::Cache<T>,
        owner_key: u64,
    ) -> Result<Decision, Error> {
        if self.decision != Decision::Need(Next::CacheLookup) {
            return Err(Error::InvalidContinuation);
        }
        let lookup = cache.lookup(owner_key);
        self.observed.cache_lookup = Some(match lookup {
            Ok(_) => NvStatus::OK,
            Err(status) => status,
        });
        if let Ok((handle, bytes, checksum)) = lookup {
            let image = match cache.bytes(handle) {
                Ok(v) if v.len() == bytes => v,
                _ => {
                    self.decision = Decision::Safety(Error::StorageBounds);
                    return Err(Error::StorageBounds);
                }
            };
            if bytes < 4 {
                let e = Error::Bounds(SafetyError::Bounds);
                self.decision = Decision::Safety(e);
                return Err(e);
            }
            let actual = image
                .as_chunks::<4>()
                .0
                .iter()
                .fold(0u32, |sum, b| sum.wrapping_add(u32::from_le_bytes(*b)));
            self.observed.cache_checksum_valid = Some(actual == checksum);
            if actual == checksum {
                let temporary = self.temporary.as_mut().ok_or(Error::InvalidContinuation)?;
                if bytes > ACQUISITION_BYTES {
                    if let Err(error) = temporary.reallocate(bytes) {
                        self.temporary = None;
                        self.decision = match error {
                            ErrorOrMemory::Memory => {
                                state.tail.fd8 = 5;
                                Decision::Status(NvStatus(0x51))
                            }
                            ErrorOrMemory::Safety => Decision::Safety(Error::StorageBounds),
                        };
                        return Ok(self.decision);
                    }
                }
                let target = temporary
                    .buffer
                    .as_mut()
                    .ok_or(Error::InvalidContinuation)?
                    .as_mut();
                if target.len() < bytes {
                    self.decision = Decision::Safety(Error::StorageBounds);
                    return Err(Error::StorageBounds);
                }
                target[..bytes].copy_from_slice(image);
                temporary.bytes = bytes;
                temporary.source = 4;
                state.diagnostics[0] = 4;
                state.diagnostics[0x5c] = 0;
                let force = self.policy.platform_991 || self.policy.vbios_2c5 || self.gpu929 != 0;
                if self.policy.legacy_90f && !force {
                    self.decision = Decision::Selected;
                    return Ok(self.decision);
                }
                let gate = match self.factory.verify_replacement(
                    &target[..bytes],
                    self.policy.packed_pci,
                    self.policy.platform_92b,
                    &mut state.tail.patch,
                ) {
                    Ok(status) => status,
                    Err(error) => {
                        let e = Error::Bounds(error);
                        self.decision = Decision::Safety(e);
                        return Err(e);
                    }
                };
                self.observed.replacement = Some(gate);
                self.decision = if gate == NvStatus::OK {
                    Decision::Selected
                } else {
                    Decision::Need(Next::Acpi {
                        supplied_fallback: true,
                    })
                };
                return Ok(self.decision);
            }
            state.diagnostics[0x5c] = 0x27;
        } else if let Err(status) = lookup {
            if status.0 == 0x57 {
                state.diagnostics[0x5c] = 0x30;
            } else if status.0 == 0x1f {
                state.diagnostics[0x5c] = 0x21;
            }
        }
        // Actual Linux049791 is unconditionallyNV56, so049790/load is never
        // called here. No fictional registry query/data provider is required.
        self.observed.registry_query = Some(rom_tail::linux_registry_query());
        let force = self.policy.platform_991 || self.policy.vbios_2c5 || self.gpu929 != 0;
        let skip = self.policy.skip_prom_6bdd && !(self.policy.legacy_90f && !force);
        self.prom_gate = !(self.policy.legacy_90f && !force);
        self.prom_deferred = skip;
        self.decision = Decision::Need(if skip {
            Next::Acpi {
                supplied_fallback: false,
            }
        } else {
            Next::Prom
        });
        Ok(self.decision)
    }
}
#[cfg(test)]
mod tests {
    extern crate std;
    use self::std::{cell::RefCell, rc::Rc, vec, vec::Vec};
    use super::*;
    struct AcpiHistoryCase {
        spec: [u32; 5],
        decision: u32,
        status: u32,
        source: u8,
        declared: usize,
        digest: u64,
        acpi_reads: usize,
        diag: [u8; 88],
        prom_reads: usize,
    }
    include!("rom_acpi_history_vectors.rs");
    struct HistoryAcpi {
        failure: bool,
        data: Vec<u8>,
        reads: usize,
    }
    impl super::super::rom_acpi::Read for HistoryAcpi {
        fn read(&mut self, offset: u32, destination: &mut [u8]) -> Result<NvStatus, NvStatus> {
            self.reads += 1;
            if self.failure {
                return Ok(NvStatus(0xffff));
            }
            destination
                .copy_from_slice(&self.data[offset as usize..offset as usize + destination.len()]);
            Ok(NvStatus::OK)
        }
    }
    #[test]
    fn original_acpi_caller_history_priority_fallback_and_cleanup_match() {
        use super::super::rom_acpi::acpi_time;
        let selection = super::super::rom::PromSelection::select(
            0x14,
            0,
            super::super::RuntimeVariant::PfMonolithic,
        )
        .unwrap();
        for (index, c) in ACPI_HISTORY_CASES.iter().enumerate() {
            let [kind, skip, failure, provided, legacy] = c.spec;
            let mut state = State::<4> {
                source: rom_source::State {
                    initialized_1728: true,
                    gpu_929: 0,
                },
                ..Default::default()
            };
            let stats = Rc::new(RefCell::new(Stats::default()));
            let data = if provided != 0 { image(provided) } else { None };
            let mut attempt = supplied(
                binding(),
                factory(),
                Policy {
                    skip_prom_6bdd: skip != 0,
                    legacy_90f: legacy != 0,
                    packed_pci: 0x1db510de,
                    ..Default::default()
                },
                &mut state,
                data.as_deref(),
                Memory {
                    stats: stats.clone(),
                    fail: 0,
                },
                &mut Boot(0),
                None::<rom_source::Display<'_, Boot>>,
            );
            let cache = super::super::rom_cache::Cache::new(Memory {
                stats: stats.clone(),
                fail: 0,
            });
            if attempt.decision() == Decision::Need(Next::CacheLookup) {
                attempt.resume_cache(&mut state, &cache, 999).unwrap();
            }
            let mut rom = image(kind).unwrap();
            rom.resize(ACQUISITION_BYTES, 0);
            let mut io = PromIo {
                data: rom,
                trace: Vec::new(),
            };
            let mut acpi = image(2).unwrap();
            acpi.resize(0x100000, 0);
            let mut source = HistoryAcpi {
                data: acpi,
                failure: failure != 0,
                reads: 0,
            };
            for _ in 0..4 {
                match attempt.decision() {
                    Decision::Need(Next::Prom) => {
                        attempt
                            .resume_prom(&mut state, selection, false, &mut io)
                            .unwrap();
                    }
                    Decision::Need(Next::Acpi { .. }) => {
                        attempt
                            .resume_acpi(
                                &mut state,
                                &mut source,
                                &mut acpi_time::session(false),
                                &mut acpi_time::NoClockPolicy { reset: false },
                            )
                            .unwrap();
                    }
                    _ => break,
                }
            }
            let code = match attempt.decision() {
                Decision::Selected => 1,
                Decision::Need(Next::LegacyPhysical) => 2,
                Decision::Status(status) => {
                    assert_eq!(status.0, c.status);
                    3
                }
                d => panic!("case{index} {d:?}"),
            };
            assert_eq!(code, c.decision, "case{index} {:?}", c.spec);
            assert_eq!(state.diagnostics[0], c.source, "case{index}");
            assert_eq!(&state.diagnostics[0x164..0x1bc], &c.diag, "case{index}");
            assert_eq!(source.reads, c.acpi_reads, "case{index}");
            assert_eq!(io.trace.len() / 4, c.prom_reads, "case{index}");
            if c.decision == 1 {
                let bytes = attempt.temporary().unwrap().bytes().unwrap();
                assert_eq!(bytes.len(), c.declared, "case{index}");
                assert_eq!(digest(bytes), c.digest, "case{index}");
            }
            if c.decision == 3 {
                assert!(attempt.temporary().is_none(), "case{index}");
            }
            drop(attempt);
            assert_eq!(stats.borrow().live, 0, "case{index}");
        }
    }
    struct PromCase {
        spec: [u32; 5],
        decision: u32,
        source: u8,
        bytes: usize,
        digest: u64,
        trace_count: usize,
        trace_digest: u64,
        diag: [u8; 88],
        descriptor_diag: u8,
        fallback: bool,
        bit: u32,
        primary: u32,
        dcb: u32,
    }
    struct PromReadCase {
        offset: u32,
        width: u32,
        value: u32,
        trace_count: usize,
        trace_digest: u64,
    }
    struct PromBaseCase {
        version: u32,
        base: u32,
        bad_rfrd: bool,
        status: u32,
        result: u32,
        trace_count: usize,
        trace_digest: u64,
    }
    include!("rom_prom_vectors.rs");
    struct PromIo {
        data: Vec<u8>,
        trace: Vec<u8>,
    }
    impl RegisterIo for PromIo {
        fn read32(&mut self, offset: u32) -> Result<u32, NvStatus> {
            assert_eq!(offset & 3, 0);
            assert!((0x300000..0x380000).contains(&offset));
            self.trace.extend_from_slice(&offset.to_le_bytes());
            let at = (offset - 0x300000) as usize;
            Ok(u32::from_le_bytes(
                self.data[at..at + 4].try_into().unwrap(),
            ))
        }
        fn write32(&mut self, _: u32, _: u32) -> Result<(), NvStatus> {
            panic!("PROM read cannot write")
        }
    }
    #[test]
    fn original_formatted_prom_accessor_values_and_order_match() {
        let selection = super::super::rom::PromSelection::select(
            0x14,
            0,
            super::super::RuntimeVariant::PfMonolithic,
        )
        .unwrap();
        for c in PROM_READ_CASES {
            let mut io = PromIo {
                data: (0..2048).map(|n| (n & 255) as u8).collect(),
                trace: Vec::new(),
            };
            let value = super::super::rom_prom::Reader::new(selection, &mut io)
                .read(c.offset, c.width)
                .unwrap();
            assert_eq!(value, c.value);
            assert_eq!(io.trace.len() / 4, c.trace_count);
            assert_eq!(digest(&io.trace), c.trace_digest);
        }
    }
    #[test]
    fn original_physical_nvgi_rfrd_lookup_status_and_order_match() {
        let selection = super::super::rom::PromSelection::select(
            0x14,
            0,
            super::super::RuntimeVariant::PfMonolithic,
        )
        .unwrap();
        for c in PROM_BASE_CASES {
            let mut data = vec![0; ACQUISITION_BYTES];
            w32(&mut data, 0, if c.version == 255 { 0 } else { 0x4947564e });
            w32(&mut data, 4, (8 << 16) | (c.version << 8));
            w32(&mut data, 8, 0x20);
            w32(&mut data, 12, c.base);
            w32(&mut data, 0x20, 0x40);
            w32(&mut data, 0x1040, if c.bad_rfrd { 0 } else { 0x44524652 });
            w32(&mut data, 0x1048, c.base);
            let mut io = PromIo {
                data,
                trace: Vec::new(),
            };
            let result = super::super::rom_prom::Reader::new(selection, &mut io)
                .lookup_base()
                .unwrap();
            match result {
                Ok(base) => {
                    assert_eq!(c.status, 0);
                    assert_eq!(base, c.result);
                }
                Err(status) => {
                    assert_eq!(status.0, c.status);
                    assert_eq!(c.result, 0xdeadbeef);
                }
            }
            assert_eq!(io.trace.len() / 4, c.trace_count);
            assert_eq!(digest(&io.trace), c.trace_digest);
            // Stock decodes a CPU image with the same function: same base or status.
            let image = super::super::rom_descriptors::lookup_base(false, &mut |offset, _| {
                super::super::rom_validate::dword(&io.data, offset)
            });
            assert_eq!(image, Ok(result));
        }
    }
    #[test]
    fn actual_original_prom_metadata_read_order_copy_validation_and_priority_match() {
        let selection = super::super::rom::PromSelection::select(
            0x14,
            0,
            super::super::RuntimeVariant::PfMonolithic,
        )
        .unwrap();
        for (index, c) in PROM_CASES.iter().enumerate() {
            let [kind, legacy, force, bypass, prelist] = c.spec;
            let mut state = State::<4> {
                source: rom_source::State {
                    initialized_1728: true,
                    gpu_929: 0,
                },
                ..Default::default()
            };
            state.tail.patch.primary_510 = 0xaabbccdd;
            state.tail.patch.dcb_17c = 0x11223344;
            if prelist != 0 {
                state.tail.descriptors =
                    Some(rom_descriptors::parse_owned_gv100(&image(2).unwrap()).unwrap());
            }
            let stats = Rc::new(RefCell::new(Stats::default()));
            let mut attempt = supplied(
                binding(),
                factory(),
                Policy {
                    legacy_90f: legacy != 0,
                    platform_991: force != 0,
                    packed_pci: 0x1db510de,
                    ..Default::default()
                },
                &mut state,
                None,
                Memory {
                    stats: stats.clone(),
                    fail: 0,
                },
                &mut Boot(0),
                None::<rom_source::Display<'_, Boot>>,
            );
            let cache = super::super::rom_cache::Cache::new(Memory {
                stats: stats.clone(),
                fail: 0,
            });
            assert_eq!(
                attempt.resume_cache(&mut state, &cache, 999),
                Ok(Decision::Need(Next::Prom))
            );
            let mut data = image(kind).unwrap();
            data.resize(ACQUISITION_BYTES, 0);
            let mut io = PromIo {
                data,
                trace: Vec::new(),
            };
            let decision = attempt
                .resume_prom(&mut state, selection, bypass != 0, &mut io)
                .unwrap();
            let code = match decision {
                Decision::Selected => 1,
                Decision::Need(Next::Acpi { supplied_fallback }) => {
                    assert_eq!(supplied_fallback, c.fallback, "case{index}");
                    2
                }
                Decision::Need(Next::LegacyPhysical) => 3,
                _ => panic!("case{index} {decision:?}"),
            };
            assert_eq!(code, c.decision, "case{index} {:?}", c.spec);
            assert_eq!(state.diagnostics[0], c.source, "case{index}");
            assert_eq!(&state.diagnostics[0x10c..0x164], &c.diag, "case{index}");
            assert_eq!(
                state.tail.descriptor_diagnostic_1248, c.descriptor_diag,
                "case{index}"
            );
            assert_eq!(
                (
                    state.tail.patch.bit_offset_2f8,
                    state.tail.patch.primary_510,
                    state.tail.patch.dcb_17c
                ),
                (c.bit, c.primary, c.dcb),
                "case{index}"
            );
            assert_eq!(
                io.trace.len() / 4,
                c.trace_count,
                "case{index} {:?}",
                c.spec
            );
            assert_eq!(
                digest(&io.trace),
                c.trace_digest,
                "case{index} {:?}",
                c.spec
            );
            if c.source == 7 {
                let temporary = attempt.temporary().unwrap();
                assert_eq!(temporary.bytes().unwrap().len(), c.bytes, "case{index}");
                assert_eq!(digest(temporary.bytes().unwrap()), c.digest, "case{index}");
            }
            assert_eq!(stats.borrow().requests, [ACQUISITION_BYTES]);
        }
    }
    struct Case {
        spec: [u32; 14],
        decision: u32,
        status: u32,
        bytes: usize,
        capacity: usize,
        digest: u64,
        normalize: u32,
        parse: u32,
        replacement: u32,
        diagnostic: u8,
        source: u8,
        bit: u32,
        primary: u32,
        dcb: u32,
        fd8: u32,
        gpu929: u8,
        initialized: u8,
        visible: bool,
        prehook: usize,
        alloc_count: usize,
        allocations: [usize; 2],
        fallback: bool,
    }
    include!("rom_acquire_vectors.rs");
    struct CachedCase {
        spec: [u32; 13],
        decision: u32,
        status: u32,
        source: u8,
        cache_diag: u8,
        bytes: usize,
        capacity: usize,
        digest: u64,
        lookup: u32,
        replacement: u32,
        registry_query: usize,
        registry_load: usize,
        bit: u32,
        primary: u32,
        dcb: u32,
        fd8: u32,
        gpu929: u8,
        visible: bool,
        fallback: bool,
        alloc_count: usize,
        allocations: [usize; 2],
        cache_refs: u32,
    }
    include!("rom_cached_source_vectors.rs");
    fn w16(b: &mut [u8], o: usize, v: u16) {
        b[o..o + 2].copy_from_slice(&v.to_le_bytes());
    }
    fn w32(b: &mut [u8], o: usize, v: u32) {
        b[o..o + 4].copy_from_slice(&v.to_le_bytes());
    }
    fn image(kind: u32) -> Option<Vec<u8>> {
        if kind == 0 {
            return None;
        }
        if kind == 1 {
            return Some(Vec::new());
        }
        let mut b = vec![0; if kind == 7 { 0x80001 } else { 512 }];
        w16(&mut b, 0, 0xaa55);
        w16(&mut b, 0x18, 0x40);
        w32(&mut b, 0x40, 0x52494350);
        w32(&mut b, 0x44, 0x1db510de);
        b[0x4f] = 3;
        b[0x50] = 1;
        b[0x55] = 0x80;
        if kind != 5 {
            b[0x80..0x8c].copy_from_slice(&[0xff, 0xb8, b'B', b'I', b'T', 0, 0, 0, 12, 8, 2, 0]);
            b[0x8b] = 0u8.wrapping_sub(b[0x80..0x8b].iter().fold(0u8, |s, v| s.wrapping_add(*v)));
            b[0x8c..0x90].copy_from_slice(&[b'B', 1, 22, 0]);
            w32(&mut b, 0x90, 0x100);
            b[0x94..0x98].copy_from_slice(&[b'i', 1, 11, 0]);
            w32(&mut b, 0x98, 0x180);
            w32(&mut b, 0x100, 0x12340001);
            w32(&mut b, 0x180, 0x12340002);
        }
        w16(&mut b, 0x36, 0x1a0);
        b[0x1a0..0x1a4].copy_from_slice(&[0x40, 23, 5, 8]);
        w32(
            &mut b,
            0x1a6,
            if kind == 4 { 0x12345678 } else { 0x4edcbdcb },
        );
        if kind == 6 {
            w16(&mut b, 0, 0x1234);
        }
        b[511] = 0u8
            .wrapping_sub(b[..511].iter().fold(0u8, |s, v| s.wrapping_add(*v)))
            .wrapping_add(u8::from(kind == 3));
        if kind == 8 || kind == 9 {
            let mut prefix = vec![0; 16];
            w32(&mut prefix, 0, 0x4947564e);
            w32(&mut prefix, 4, 0x80100);
            w32(&mut prefix, 12, 16);
            prefix.extend_from_slice(&b);
            b = prefix;
            if kind == 9 {
                w16(&mut b, 16, 0x1234);
            }
        }
        Some(b)
    }
    #[derive(Default)]
    struct Stats {
        requests: Vec<usize>,
        live: usize,
        freed: usize,
    }
    struct Memory {
        stats: Rc<RefCell<Stats>>,
        fail: usize,
    }
    impl Storage for Memory {
        type Buffer = Vec<u8>;
        fn allocate(&mut self, n: usize) -> Result<Vec<u8>, NvStatus> {
            let mut stats = self.stats.borrow_mut();
            stats.requests.push(n);
            if self.fail != 0 && stats.requests.len() == self.fail {
                return Err(NvStatus(0x51));
            }
            stats.live += 1;
            Ok(vec![0; n])
        }
        fn free(&mut self, _: Vec<u8>) {
            let mut s = self.stats.borrow_mut();
            s.live -= 1;
            s.freed += 1;
        }
    }
    struct Boot(u32);
    impl RegisterIo for Boot {
        fn read32(&mut self, o: u32) -> Result<u32, NvStatus> {
            assert_eq!(o, 0x1580);
            Ok(self.0)
        }
        fn write32(&mut self, _: u32, _: u32) -> Result<(), NvStatus> {
            panic!("no register writes")
        }
    }
    fn binding() -> rom_source::Selection {
        rom_source::Selection::select(0x14, 0, super::super::RuntimeVariant::PfMonolithic).unwrap()
    }
    fn factory() -> Gv100PfFactory {
        Gv100PfFactory::select(0x14, 0, super::super::RuntimeVariant::PfMonolithic).unwrap()
    }
    fn digest(data: &[u8]) -> u64 {
        data.iter().fold(0xcbf29ce484222325, |s, v| {
            (s ^ u64::from(*v)).wrapping_mul(0x100000001b3)
        })
    }
    #[test]
    fn full_original_supplied_prefix_priority_status_mutation_and_ownership_match() {
        for (index, c) in ACQUIRE_CASES.iter().enumerate() {
            let p = c.spec;
            let policy = Policy {
                pmu_present: p[0] != 0,
                image_already_owned: p[1] != 0,
                platform_994: p[4] != 0,
                legacy_90f: p[5] != 0,
                platform_991: p[6] != 0,
                vbios_2c5: p[7] != 0,
                platform_92b: p[8] != 0,
                vbios_2c7: p[9] != 0,
                skip_prom_6bdd: false,
                packed_pci: 0x1db510de,
            };
            let mut state = State::<4> {
                source: rom_source::State {
                    initialized_1728: p[2] != 0,
                    gpu_929: p[3] as u8,
                },
                ..Default::default()
            };
            state.tail.patch.primary_510 = 0xaabbccdd;
            state.tail.patch.dcb_17c = 0x11223344;
            if p[12] != 0 {
                let mut previous = image(2).unwrap();
                previous.resize(1024, 0);
                previous[0x50] = 2;
                previous[1023] =
                    0u8.wrapping_sub(previous[..1023].iter().fold(0u8, |s, v| s.wrapping_add(*v)));
                state.tail.descriptors =
                    Some(rom_descriptors::parse_owned_gv100(&previous).unwrap());
            }
            let data = image(p[10]);
            let stats = Rc::new(RefCell::new(Stats::default()));
            let attempt = supplied(
                binding(),
                factory(),
                policy,
                &mut state,
                data.as_deref(),
                Memory {
                    stats: stats.clone(),
                    fail: p[11] as usize,
                },
                &mut Boot(p[13]),
                None::<rom_source::Display<Boot>>,
            );
            let decision = match attempt.decision() {
                Decision::AlreadyOwned => 0,
                Decision::Selected => 1,
                Decision::Need(Next::RegistryBlob) => 2,
                Decision::Need(Next::GpuDescriptorParse) => 3,
                Decision::Need(Next::CacheLookup) => 4,
                Decision::Need(Next::Acpi { .. }) => 5,
                Decision::Status(_) => 7,
                other => panic!("case {index} unexpected {other:?}"),
            };
            assert_eq!(decision, c.decision, "case {index} {:?}", c.spec);
            if let Decision::Status(status) = attempt.decision() {
                assert_eq!(status.0, c.status);
            }
            if let Decision::Need(Next::Acpi { supplied_fallback }) = attempt.decision() {
                assert_eq!(supplied_fallback, c.fallback);
            }
            let observed = attempt.observed();
            assert_eq!(
                (
                    observed.normalize.map_or(u32::MAX, |s| s.0),
                    observed.parse.map_or(u32::MAX, |s| s.0),
                    observed.replacement.map_or(u32::MAX, |s| s.0)
                ),
                (c.normalize, c.parse, c.replacement),
                "case {index} stages"
            );
            assert_eq!(
                observed.primary_visible, c.visible,
                "case {index} primary pointer"
            );
            assert_eq!(usize::from(observed.prehook_executed), c.prehook);
            assert_eq!(
                (
                    state.source.gpu_929,
                    u8::from(state.source.initialized_1728)
                ),
                (c.gpu929, c.initialized),
                "case {index} source init"
            );
            assert_eq!(
                (
                    state.tail.patch.bit_offset_2f8,
                    state.tail.patch.primary_510,
                    state.tail.patch.dcb_17c,
                    state.tail.fd8
                ),
                (c.bit, c.primary, c.dcb, c.fd8),
                "case {index} metadata"
            );
            assert_eq!(
                (state.diagnostics[0], state.diagnostics[0x26c]),
                (c.source, c.diagnostic),
                "case {index} diagnostics"
            );
            for i in 0..7 {
                assert_eq!(state.diagnostics[4 + i * 0x58], 0x34);
            }
            let bytes = attempt.temporary().and_then(|t| t.bytes()).unwrap_or(&[]);
            assert_eq!(
                (
                    bytes.len(),
                    attempt.temporary().map_or(0, |t| t.capacity()),
                    digest(bytes)
                ),
                (c.bytes, c.capacity, c.digest),
                "case {index} bytes"
            );
            assert_eq!(
                stats.borrow().requests,
                &c.allocations[..c.alloc_count],
                "case {index} allocations"
            );
            if c.decision == 1 {
                let selected = attempt.into_selected().ok().unwrap();
                assert_eq!(selected.into_temporary().bytes().unwrap().len(), c.bytes);
            } else {
                drop(attempt.into_selected().err().unwrap());
            }
            assert_eq!(
                stats.borrow().live,
                0,
                "case {index} every temporary reclaimed"
            );
        }
    }
    #[test]
    fn actual_original_cached_source_lookup_checksum_priority_and_owned_copy_match() {
        for (index, c) in CACHED_CASES.iter().enumerate() {
            let p = c.spec;
            let policy = Policy {
                pmu_present: p[10] != 0,
                legacy_90f: p[3] != 0,
                platform_991: p[4] != 0,
                vbios_2c5: p[5] != 0,
                platform_92b: p[8] != 0,
                skip_prom_6bdd: p[7] != 0,
                packed_pci: 0x1db510de,
                ..Default::default()
            };
            let mut state = State::<4> {
                source: rom_source::State {
                    initialized_1728: true,
                    gpu_929: p[6] as u8,
                },
                ..Default::default()
            };
            state.tail.patch.bit_offset_2f8 = p[12];
            state.tail.patch.primary_510 = 0xaabbccdd;
            state.tail.patch.dcb_17c = 0x11223344;
            if p[11] != 0 {
                let mut previous = image(2).unwrap();
                previous.resize(1024, 0);
                previous[0x50] = 2;
                previous[1023] =
                    0u8.wrapping_sub(previous[..1023].iter().fold(0u8, |s, v| s.wrapping_add(*v)));
                state.tail.descriptors =
                    Some(rom_descriptors::parse_owned_gv100(&previous).unwrap());
            }
            let cache_stats = Rc::new(RefCell::new(Stats::default()));
            let mut cache = super::super::rom_cache::Cache::new(Memory {
                stats: cache_stats.clone(),
                fail: 0,
            });
            let data = image(p[0]);
            let seeded = if p[1] != 0 {
                if let Some(data) = data.as_ref().filter(|v| !v.is_empty()) {
                    let checksum = data
                        .as_chunks::<4>()
                        .0
                        .iter()
                        .fold(0u32, |sum, b| sum.wrapping_add(u32::from_le_bytes(*b)))
                        .wrapping_add(u32::from(p[2] == 0));
                    cache
                        .handoff(data, checksum, if p[1] == 1 { 999 } else { 123 })
                        .published
                } else {
                    None
                }
            } else {
                None
            };
            let stats = Rc::new(RefCell::new(Stats::default()));
            let mut attempt = supplied(
                binding(),
                factory(),
                policy,
                &mut state,
                None,
                Memory {
                    stats: stats.clone(),
                    fail: if p[9] != 0 { 2 } else { 0 },
                },
                &mut Boot(0),
                None::<rom_source::Display<Boot>>,
            );
            assert_eq!(attempt.decision(), Decision::Need(Next::CacheLookup));
            let got = attempt.resume_cache(&mut state, &cache, 999).unwrap();
            let decision = match got {
                Decision::Selected => 1,
                Decision::Need(Next::Prom) => 2,
                Decision::Need(Next::Acpi { .. }) => 3,
                Decision::Need(Next::GpuDescriptorParse) => 4,
                Decision::Status(_) => 5,
                other => panic!("case {index} unexpected {other:?}"),
            };
            assert_eq!(decision, c.decision, "cached case {index} {:?}", c.spec);
            if let Decision::Status(status) = got {
                assert_eq!(status.0, c.status);
            }
            if let Decision::Need(Next::Acpi { supplied_fallback }) = got {
                assert_eq!(supplied_fallback, c.fallback);
            }
            let observed = attempt.observed();
            assert_eq!(
                observed.cache_lookup.map_or(u32::MAX, |s| s.0),
                c.lookup,
                "case {index} lookup"
            );
            assert_eq!(
                observed.cache_checksum_valid,
                if c.lookup == 0 { Some(p[2] != 0) } else { None }
            );
            assert_eq!(
                observed.replacement.map_or(u32::MAX, |s| s.0),
                c.replacement,
                "case {index} gate"
            );
            assert_eq!(
                observed.registry_query,
                if c.registry_query == 0 {
                    None
                } else {
                    Some(NvStatus::NOT_SUPPORTED)
                }
            );
            assert_eq!(c.registry_load, 0); // actualLinuxquery56 forbidsload
            assert_eq!(observed.primary_visible, c.visible);
            assert_eq!(
                (state.diagnostics[0], state.diagnostics[0x5c]),
                (c.source, c.cache_diag),
                "case {index} diagnostics"
            );
            assert_eq!(
                (
                    state.tail.patch.bit_offset_2f8,
                    state.tail.patch.primary_510,
                    state.tail.patch.dcb_17c,
                    state.tail.fd8,
                    state.source.gpu_929
                ),
                (c.bit, c.primary, c.dcb, c.fd8, c.gpu929),
                "case {index} metadata"
            );
            let bytes = attempt.temporary().and_then(|t| t.bytes()).unwrap_or(&[]);
            assert_eq!(
                (
                    bytes.len(),
                    attempt.temporary().map_or(0, |t| t.capacity()),
                    digest(bytes)
                ),
                (c.bytes, c.capacity, c.digest),
                "case {index} copied bytes"
            );
            assert_eq!(stats.borrow().requests, &c.allocations[..c.alloc_count]);
            assert_eq!(
                seeded.map_or(0, |h| cache.references(h).unwrap()),
                c.cache_refs,
                "case {index} lookup must not acquire ref"
            );
            if c.decision == 1 {
                let selected = attempt.into_selected().ok().unwrap();
                assert_eq!(selected.into_temporary().source_id(), 4);
            } else {
                drop(attempt.into_selected().err().unwrap());
            }
            assert_eq!(stats.borrow().live, 0);
            drop(cache);
            assert_eq!(cache_stats.borrow().live, 0);
        }
    }
    #[test]
    fn cache_wrong_phase_and_underflow_are_explicit_retained_safety_errors() {
        let cache_stats = Rc::new(RefCell::new(Stats::default()));
        let mut cache = super::super::rom_cache::Cache::new(Memory {
            stats: cache_stats.clone(),
            fail: 0,
        });
        let tiny = cache.handoff(&[1, 2, 3], 0, 999).published.unwrap();
        let stats = Rc::new(RefCell::new(Stats::default()));
        let mut state = State::<1>::default();
        let mut blocked = supplied(
            binding(),
            factory(),
            Policy {
                platform_994: true,
                ..Default::default()
            },
            &mut state,
            None,
            Memory {
                stats: stats.clone(),
                fail: 0,
            },
            &mut Boot(0),
            None::<rom_source::Display<Boot>>,
        );
        assert_eq!(
            blocked.resume_cache(&mut state, &cache, 999),
            Err(Error::InvalidContinuation)
        );
        assert_eq!(blocked.decision(), Decision::Need(Next::RegistryBlob));
        assert!(blocked.into_selected().is_err());
        assert_eq!(stats.borrow().live, 0);
        let mut state = State::<1>::default();
        let mut attempt = supplied(
            binding(),
            factory(),
            Policy::default(),
            &mut state,
            None,
            Memory {
                stats: stats.clone(),
                fail: 0,
            },
            &mut Boot(0),
            None::<rom_source::Display<Boot>>,
        );
        assert_eq!(
            attempt.resume_cache(&mut state, &cache, 999),
            Err(Error::Bounds(SafetyError::Bounds))
        );
        assert_eq!(
            attempt.decision(),
            Decision::Safety(Error::Bounds(SafetyError::Bounds))
        );
        assert!(attempt.temporary().unwrap().bytes().unwrap().is_empty());
        assert_eq!(cache.references(tiny).unwrap(), 1);
        assert!(attempt.into_selected().is_err());
        assert_eq!(stats.borrow().live, 0);
        drop(cache);
        assert_eq!(cache_stats.borrow().live, 0);
    }
    #[test]
    fn explicit_storage_bounds_and_source_failure_retain_no_false_winner() {
        struct Bad;
        impl Storage for Bad {
            type Buffer = Vec<u8>;
            fn allocate(&mut self, _: usize) -> Result<Vec<u8>, NvStatus> {
                Ok(vec![0; 1])
            }
            fn free(&mut self, _: Vec<u8>) {}
        }
        let mut state = State::<1>::default();
        let a = supplied(
            binding(),
            factory(),
            Policy::default(),
            &mut state,
            None,
            Bad,
            &mut Boot(0),
            None::<rom_source::Display<Boot>>,
        );
        assert_eq!(a.decision(), Decision::Safety(Error::StorageBounds));
        assert!(a.into_selected().is_err());
        struct Fail;
        impl RegisterIo for Fail {
            fn read32(&mut self, _: u32) -> Result<u32, NvStatus> {
                Err(NvStatus(0x40))
            }
            fn write32(&mut self, _: u32, _: u32) -> Result<(), NvStatus> {
                panic!()
            }
        }
        let stats = Rc::new(RefCell::new(Stats::default()));
        let mut state = State::<1>::default();
        let a = supplied(
            binding(),
            factory(),
            Policy::default(),
            &mut state,
            None,
            Memory {
                stats: stats.clone(),
                fail: 0,
            },
            &mut Fail,
            None::<rom_source::Display<Fail>>,
        );
        assert_eq!(
            a.decision(),
            Decision::Safety(Error::Source(rom_source::Error::Register(NvStatus(0x40))))
        );
        assert!(!state.source.initialized_1728);
        assert!(stats.borrow().requests.is_empty());
        assert!(a.into_selected().is_err());
    }
}
