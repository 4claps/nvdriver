//! Transactional adapter/object lifecycle recovered from proprietary 580.178.04.
//!
//! Object construction is distinct from hardware readiness. Every allocation,
//! OS binding and initialization operation is supplied by an owning backend.
//! No backend that drives hardware is included in this module. Physical PF
//! monolithic construction must select original runtime3/HALindex2 (_nv030235),
//! and hardware initialization must include full _nv031221/_nv031218 wrappers;
//! VF/base _nv030234/_nv031220/_nv031217 are not substitutes.
use core::sync::atomic::{AtomicU64, Ordering};
use nv_rs_abi::NvStatus;
pub mod acpi_nbci;
pub mod acr_image;
pub mod acr_inputs;
pub mod acr_load;
pub mod acr_load_bar2;
pub mod acr_unload;
pub mod acr_wpr_region;
pub mod ada_tensor_unlock;
pub mod base_load;
pub mod base_post_load;
pub mod base_pre_init;
pub mod bus_stage;
pub mod cbc_compbit;
pub mod chip_arch;
pub mod cilp_preempt;
pub mod class_list_gmc;
pub mod clock_assemble;
pub mod clock_cache;
pub mod clock_factory;
pub mod clock_gating;
pub mod clock_gating_feature_tables;
pub mod clock_gating_providers;
pub mod clock_gating_tables;
pub mod clock_inputs;
pub mod clock_level;
pub mod clock_level_memory;
pub mod clock_objects;
pub mod clock_owned;
pub mod clock_pool;
pub mod clock_preinit;
pub mod clock_registry;
pub mod clock_resources;
pub mod cpu_rm_info;
pub mod crashcat;
pub mod ctxsw_dump;
pub mod display;
pub mod display_kms;
pub mod display_maps;
pub mod display_model;
pub mod display_outputs;
pub mod dp_aux;
pub mod drm_peermem;
pub mod ecc_poison;
pub mod edp_power;
pub mod engine_bodies;
pub mod engine_bodies_more;
pub mod engine_construct;
#[cfg(test)]
mod engine_live_support;
pub mod engine_set;
pub mod engine_set_tables;
#[cfg(test)]
mod fake_gsp;
pub mod falcon_boot;
pub mod falcon_imem;
pub mod falcon_ls_start;
pub mod fan_cooler;
pub mod fb_heap_gmc;
pub mod fecs_mailbox;
pub mod firmware_pack;
pub mod firmware_signature;
pub mod firmware_unpack;
pub mod fsp;
pub mod ga10x_gsp;
pub mod gddr5x_timings;
pub mod gm107_clock;
pub mod gm107_p0_boost;
pub mod gm200_wpr;
pub mod gmmu_fault_buffer_size;
pub mod gp100_app_clock;
pub mod gp100_clock_domains;
pub mod gp100_clock_tables;
pub mod gp100_cold_devinit;
pub mod gp100_cold_devinit_pio;
pub mod gp100_cold_fb;
pub mod gp100_cold_post;
pub mod gp100_fallback;
pub mod gp100_gating;
pub mod gp100_guard;
pub mod gp100_halt;
pub mod gp100_held_low;
pub mod gp100_idle;
pub mod gp100_inforom;
pub mod gp100_ladder;
pub mod gp100_move_watch;
pub mod gp100_nonstall;
pub mod gp100_operating_point;
pub mod gp100_park_lock;
pub mod gp100_perf_tables;
pub mod gp100_plan_default;
pub mod gp100_pmgr;
pub mod gp100_pmu_tables;
pub mod gp100_power_cap;
pub mod gp100_power_sensor;
#[cfg(test)]
mod gp100_rails_rom_tests;
pub mod gp100_replay;
pub mod gp100_restore;
pub mod gp100_rtos;
pub mod gp100_thermal;
pub mod gp100_util;
pub mod gp100_vbios_devinit;
#[cfg(test)]
mod gp100_vbios_rom_tests;
pub mod gp100_vbios_tables;
pub mod gp100_voltage;
pub mod gp106_acr;
pub mod gp106_acr_verify;
pub mod gp106_early;
pub mod gp106_sec2_boot;
pub mod gp106_sec2_control;
pub mod gp106_sec2_inputs;
pub mod gp106_sec2_run;
pub mod gp106_sec2_tlb;
pub mod gp106_upload;
pub mod gp106_wpr;
pub mod gp107_acr;
pub mod gp107_boost;
pub mod gp107_clock_control;
pub mod gp107_clock_domains;
pub mod gp107_clock_fll;
pub mod gp107_clock_points;
pub mod gp107_clock_programs;
pub mod gp107_clock_pstate;
pub mod gp107_clock_thermal;
pub mod gp107_clock_transition;
pub mod gp107_clock_vfe;
pub mod gp107_clock_vin;
pub mod gp107_pmu_init;
pub mod gp107_sec2;
pub mod gp107_voltage;
pub mod gp107_wpr;
pub mod gr_fecs_start;
pub mod gr_golden;
pub mod gr_images;
pub mod gr_init;
pub mod gr_level;
pub mod gr_load;
pub mod gr_load_sequence;
pub mod gr_netlist;
pub mod gr_unload;
pub mod gr_zbc;
pub mod gsp_boot;
pub mod gsp_gmc;
pub mod gsp_image;
pub mod gsp_pointer_controls;
pub mod gsp_rpc;
pub mod gsp_rpc_codec;
pub mod gsp_sequencer;
pub mod gsp_split_turing;
pub mod gsp_transport;
pub mod gsp_ucode;
pub mod gv100_ce_scrub;
pub mod gv100_irq_service;
pub mod gv100_p0_boost;
pub mod gv100_pmu_tables;
pub mod hbm_clock;
pub mod hdcp;
pub mod host_time;
pub mod hwmon_telemetry;
pub mod hwpm;
pub mod inforom_spi;
pub mod instances;
pub mod intr_init;
pub mod intr_table;
pub mod kernel_mc;
pub mod l2_cache;
pub mod legacy_hal;
pub mod level_guard;
pub mod lpwr_pg;
pub mod lsf_entry;
pub mod lsf_image;
pub mod lsfm_mask;
pub mod mc_init;
pub mod mc_load;
pub mod mc_reset;
pub mod mem_scrub;
pub mod memsys_zbc;
pub mod mig_fabric;
pub mod msgq_gmc;
pub mod msix;
pub mod multi_gpu;
pub mod nvdec_hs_inputs;
pub mod nvdec_hs_run;
pub mod nvkv;
pub mod nvlink;
pub mod nvlink_c2c;
pub mod nvlink_gv100;
pub mod nvlink_telemetry;
pub mod nvls_multicast;
pub mod ofa_nvjpg;
pub mod pascal_cilp;
pub mod pascal_grctx;
pub mod pascal_sm_order;
pub mod pcie_bif;
pub mod pf;
pub mod pf_construct;
pub mod pmgr_i2c;
pub mod pmu_bar2;
pub mod pmu_command_memory;
pub mod pmu_deferred;
pub mod pmu_dmem;
pub mod pmu_events;
pub mod pmu_fbq;
pub mod pmu_init;
pub mod pmu_irq;
pub mod pmu_irq_service;
pub mod pmu_level;
pub mod pmu_ls_start;
pub mod pmu_pmgr;
pub mod pmu_post_init;
pub mod pmu_queue;
pub mod pmu_reply;
pub mod pmu_reset;
pub mod pmu_sequence;
pub mod pmu_surface_size;
pub mod pmu_task_stack;
pub mod pmu_unload;
pub mod pmu_volt;
pub mod pmu_wait;
pub mod pramin_plan;
pub mod rc_recovery;
pub mod rc_watchdog;
pub mod rom;
pub mod rom_acpi;
pub mod rom_acquire;
pub mod rom_bit;
pub mod rom_cache;
pub mod rom_dcb;
pub mod rom_dcb_factory;
pub mod rom_descriptors;
pub mod rom_fw;
pub mod rom_patch;
pub mod rom_prom;
pub mod rom_source;
pub mod rom_tail;
pub mod rom_transform;
pub mod rom_validate;
pub mod rtd3_pm;
pub mod sriov_vgpu;
pub mod stage;
pub mod stall_scope;
pub mod sync_timeline;
pub mod thermal_power;
pub mod thread_timeout;
pub mod timeout;
pub mod timer;
pub mod vbios_devinit;
pub mod video_falcon;
pub mod vrr_gsync;
pub mod wpr_blob;
pub mod wpr_shadow;

/// Exact original _nv006055 runtime-to-HAL selector. Callers must select the
/// actual virtualization/firmware policy; PF monolithic is not a global default.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum RuntimeVariant {
    Vf = 1,
    PfKernelOnly = 2,
    PfMonolithic = 3,
}
impl RuntimeVariant {
    pub const fn hal_index(self) -> u16 {
        match self {
            Self::Vf => 0,
            Self::PfKernelOnly => 1,
            Self::PfMonolithic => 2,
        }
    }
}
impl TryFrom<u32> for RuntimeVariant {
    type Error = NvStatus;
    fn try_from(value: u32) -> Result<Self, NvStatus> {
        match value {
            1 => Ok(Self::Vf),
            2 => Ok(Self::PfKernelOnly),
            3 => Ok(Self::PfMonolithic),
            _ => Err(NvStatus::NOT_SUPPORTED),
        }
    }
}

static NEXT_REGISTRY: AtomicU64 = AtomicU64::new(1);
pub const GPU_OBJECT_BYTES: usize = 0x6e70;
pub const CONSTRUCTOR_SCRATCH_BYTES: usize = 0xa0;
pub const MAX_ADAPTERS: usize = 32;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Base {
    Object,
    GpuHalspecOwner,
    RmHalspecOwner,
    Traceable,
}
const BASES: [Base; 4] = [
    Base::Object,
    Base::GpuHalspecOwner,
    Base::RmHalspecOwner,
    Base::Traceable,
];
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Phase {
    Constructed,
    Ready,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AdapterToken {
    slot: usize,
    generation: u64,
    registry: u64,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Identity {
    pub instance: u32,
    pub gpu_id: u32,
    pub uuid: Option<[u8; 16]>,
    pub architecture: u32,
    pub implementation: u32,
    pub soc: u32,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    InvalidIndex,
    Duplicate,
    Capacity,
    Stale,
    WrongPhase,
    Backend(NvStatus),
}

/// Backend owns GPU storage and all physical resources. Rollback methods must be
/// infallible cleanup of the completed stage, and must not publish a partial GPU.
/// `construct_gpu` includes constructor-scratch allocation and dynamic callback.
/// Its success establishes software construction only, never hardware readiness.
/// Every fallible stage must clean its own partial resources before returning an
/// error; this orchestrator unwinds only earlier successfully completed stages.
pub trait Backend {
    type Gpu;
    fn register_adapter(&mut self, identity: &Identity) -> Result<(), NvStatus>;
    fn unregister_adapter(&mut self, identity: &Identity);
    fn allocate_zeroed_gpu(&mut self, bytes: usize) -> Result<Self::Gpu, NvStatus>;
    fn release_gpu(&mut self, gpu: Self::Gpu);
    fn initialize_tables(
        &mut self,
        gpu: &mut Self::Gpu,
        identity: &Identity,
    ) -> Result<(), NvStatus>;
    fn construct_base(&mut self, gpu: &mut Self::Gpu, base: Base) -> Result<(), NvStatus>;
    fn destruct_base(&mut self, gpu: &mut Self::Gpu, base: Base);
    fn initialize_fields(
        &mut self,
        gpu: &mut Self::Gpu,
        identity: &Identity,
    ) -> Result<(), NvStatus>;
    fn construct_gpu(
        &mut self,
        gpu: &mut Self::Gpu,
        identity: &Identity,
        scratch_bytes: usize,
    ) -> Result<(), NvStatus>;
    fn destruct_gpu(&mut self, gpu: &mut Self::Gpu);
    /// Must perform actual OS resource binding and hardware initialization. On
    /// failure the backend rolls back partial writes/resources before returning.
    fn initialize_hardware(&mut self, gpu: &mut Self::Gpu) -> Result<(), NvStatus>;
    fn shutdown_hardware(&mut self, gpu: &mut Self::Gpu);
}
struct Adapter<G> {
    identity: Identity,
    gpu: G,
    phase: Phase,
    generation: u64,
    visible_outside_context: bool,
}
pub struct Registry<B: Backend> {
    backend: B,
    id: u64,
    slots: [Option<Adapter<B::Gpu>>; MAX_ADAPTERS],
    generations: [u64; MAX_ADAPTERS],
}
impl<B: Backend> Registry<B> {
    pub fn new(backend: B) -> Result<Self, Error> {
        let id = NEXT_REGISTRY
            .try_update(Ordering::Relaxed, Ordering::Relaxed, |x| x.checked_add(1))
            .map_err(|_| Error::Capacity)?;
        Ok(Self {
            backend,
            id,
            slots: core::array::from_fn(|_| None),
            generations: [0; MAX_ADAPTERS],
        })
    }
    pub fn construct(&mut self, identity: Identity) -> Result<AdapterToken, Error> {
        let slot = usize::try_from(identity.instance).map_err(|_| Error::InvalidIndex)?;
        if slot >= MAX_ADAPTERS {
            return Err(Error::InvalidIndex);
        }
        if self.slots[slot].is_some() {
            return Err(Error::Duplicate);
        }
        let generation = self.generations[slot]
            .checked_add(1)
            .ok_or(Error::Capacity)?;
        self.backend
            .register_adapter(&identity)
            .map_err(Error::Backend)?;
        let mut gpu = match self.backend.allocate_zeroed_gpu(GPU_OBJECT_BYTES) {
            Ok(gpu) => gpu,
            Err(e) => {
                self.backend.unregister_adapter(&identity);
                return Err(Error::Backend(e));
            }
        };
        let mut completed = 0;
        let result = (|| {
            self.backend.initialize_tables(&mut gpu, &identity)?;
            for base in BASES {
                self.backend.construct_base(&mut gpu, base)?;
                completed += 1;
            }
            self.backend.initialize_fields(&mut gpu, &identity)?;
            self.backend
                .construct_gpu(&mut gpu, &identity, CONSTRUCTOR_SCRATCH_BYTES)
        })();
        if let Err(e) = result {
            for base in BASES[..completed].iter().rev() {
                self.backend.destruct_base(&mut gpu, *base);
            }
            self.backend.release_gpu(gpu);
            self.backend.unregister_adapter(&identity);
            return Err(Error::Backend(e));
        }
        self.generations[slot] = generation;
        self.slots[slot] = Some(Adapter {
            identity,
            gpu,
            phase: Phase::Constructed,
            generation,
            visible_outside_context: false,
        });
        Ok(AdapterToken {
            slot,
            generation,
            registry: self.id,
        })
    }
    fn validate(&self, t: AdapterToken) -> Result<(), Error> {
        if t.registry != self.id
            || !self
                .slots
                .get(t.slot)
                .is_some_and(|s| s.as_ref().is_some_and(|a| a.generation == t.generation))
        {
            return Err(Error::Stale);
        }
        Ok(())
    }
    pub fn phase(&self, t: AdapterToken) -> Result<Phase, Error> {
        self.validate(t)?;
        Ok(self.slots[t.slot].as_ref().unwrap().phase)
    }
    pub fn visible(&self, t: AdapterToken, context_slot5: bool) -> Result<bool, Error> {
        self.validate(t)?;
        Ok(context_slot5 || self.slots[t.slot].as_ref().unwrap().visible_outside_context)
    }
    /// Explicit backend-established flag corresponding to original object+0x90d.
    pub fn set_context_visibility(&mut self, t: AdapterToken, visible: bool) -> Result<(), Error> {
        self.validate(t)?;
        self.slots[t.slot].as_mut().unwrap().visible_outside_context = visible;
        Ok(())
    }
    pub fn initialize(&mut self, t: AdapterToken) -> Result<(), Error> {
        self.validate(t)?;
        let a = self.slots[t.slot].as_mut().unwrap();
        if a.phase != Phase::Constructed {
            return Err(Error::WrongPhase);
        }
        self.backend
            .initialize_hardware(&mut a.gpu)
            .map_err(Error::Backend)?;
        a.phase = Phase::Ready;
        Ok(())
    }
    pub fn remove(&mut self, t: AdapterToken) -> Result<(), Error> {
        self.validate(t)?;
        let mut a = self.slots[t.slot].take().unwrap();
        if a.phase == Phase::Ready {
            self.backend.shutdown_hardware(&mut a.gpu);
        }
        self.backend.destruct_gpu(&mut a.gpu);
        for base in BASES.iter().rev() {
            self.backend.destruct_base(&mut a.gpu, *base);
        }
        self.backend.release_gpu(a.gpu);
        self.backend.unregister_adapter(&a.identity);
        Ok(())
    }
    pub fn backend(&self) -> &B {
        &self.backend
    }
}
impl<B: Backend> Drop for Registry<B> {
    fn drop(&mut self) {
        for slot in 0..MAX_ADAPTERS {
            if let Some(a) = self.slots[slot].as_ref() {
                let t = AdapterToken {
                    slot,
                    generation: a.generation,
                    registry: self.id,
                };
                let _ = self.remove(t);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    extern crate std;
    use super::*;
    use std::vec::Vec;
    #[derive(Default)]
    struct TestBackend {
        step: usize,
        fail: usize,
        trace: Vec<&'static str>,
        hardware: bool,
    }
    impl TestBackend {
        fn step(&mut self, n: &'static str) -> Result<(), NvStatus> {
            self.step += 1;
            self.trace.push(n);
            if self.step == self.fail {
                Err(NvStatus(0x51))
            } else {
                Ok(())
            }
        }
    }
    impl Backend for TestBackend {
        type Gpu = ();
        fn register_adapter(&mut self, _: &Identity) -> Result<(), NvStatus> {
            self.step("register")
        }
        fn unregister_adapter(&mut self, _: &Identity) {
            self.trace.push("unregister");
        }
        fn allocate_zeroed_gpu(&mut self, n: usize) -> Result<(), NvStatus> {
            assert_eq!(n, GPU_OBJECT_BYTES);
            self.step("allocate")
        }
        fn release_gpu(&mut self, _: ()) {
            self.trace.push("release");
        }
        fn initialize_tables(&mut self, _: &mut (), _: &Identity) -> Result<(), NvStatus> {
            self.step("tables")
        }
        fn construct_base(&mut self, _: &mut (), _: Base) -> Result<(), NvStatus> {
            self.step("base")
        }
        fn destruct_base(&mut self, _: &mut (), _: Base) {
            self.trace.push("destroy_base");
        }
        fn initialize_fields(&mut self, _: &mut (), _: &Identity) -> Result<(), NvStatus> {
            self.step("fields")
        }
        fn construct_gpu(&mut self, _: &mut (), _: &Identity, n: usize) -> Result<(), NvStatus> {
            assert_eq!(n, CONSTRUCTOR_SCRATCH_BYTES);
            self.step("gpu")
        }
        fn destruct_gpu(&mut self, _: &mut ()) {
            self.trace.push("destroy_gpu");
        }
        fn initialize_hardware(&mut self, _: &mut ()) -> Result<(), NvStatus> {
            self.trace.push("initialize");
            if self.hardware {
                Ok(())
            } else {
                Err(NvStatus::NOT_SUPPORTED)
            }
        }
        fn shutdown_hardware(&mut self, _: &mut ()) {
            self.trace.push("shutdown");
        }
    }
    fn identity(instance: u32) -> Identity {
        Identity {
            instance,
            gpu_id: 42,
            uuid: None,
            architecture: 0x14,
            implementation: 0,
            soc: 0,
        }
    }
    #[test]
    fn runtime_routes_never_default_unknown_to_vf_or_force_monolithic() {
        assert_eq!(RuntimeVariant::try_from(1).unwrap().hal_index(), 0);
        assert_eq!(RuntimeVariant::try_from(2).unwrap().hal_index(), 1);
        assert_eq!(RuntimeVariant::try_from(3).unwrap().hal_index(), 2);
        for unknown in [0, 4, u32::MAX] {
            assert_eq!(
                RuntimeVariant::try_from(unknown),
                Err(NvStatus::NOT_SUPPORTED)
            );
        }
    }
    #[test]
    fn construction_is_not_readiness() {
        let mut r = Registry::new(TestBackend::default()).unwrap();
        let t = r.construct(identity(0)).unwrap();
        assert_eq!(r.phase(t), Ok(Phase::Constructed));
        assert_eq!(
            r.initialize(t),
            Err(Error::Backend(NvStatus::NOT_SUPPORTED))
        );
        assert_eq!(r.phase(t), Ok(Phase::Constructed));
        assert_eq!(r.visible(t, false), Ok(false));
        assert_eq!(r.visible(t, true), Ok(true));
        r.set_context_visibility(t, true).unwrap();
        assert_eq!(r.visible(t, false), Ok(true));
        r.remove(t).unwrap();
        assert_eq!(r.phase(t), Err(Error::Stale));
    }
    #[test]
    fn every_failure_rolls_back_completed_bases() {
        for fail in 1..=9 {
            let mut r = Registry::new(TestBackend {
                fail,
                ..Default::default()
            })
            .unwrap();
            assert!(r.construct(identity(1)).is_err());
            let b = r.backend();
            let bases = b.trace.iter().filter(|&&s| s == "base").count();
            let destroyed = b.trace.iter().filter(|&&s| s == "destroy_base").count();
            let completed = if (4..=7).contains(&fail) {
                bases - 1
            } else {
                bases
            };
            assert_eq!(destroyed, completed, "failure{fail}");
            assert!(r.slots.iter().all(Option::is_none));
            if fail > 1 {
                assert_eq!(b.trace.last(), Some(&"unregister"));
            }
            if fail > 2 {
                assert!(b.trace.contains(&"release"));
            }
        }
    }
    #[test]
    fn readiness_shutdown_and_reuse() {
        let mut r = Registry::new(TestBackend {
            hardware: true,
            ..Default::default()
        })
        .unwrap();
        let t = r.construct(identity(31)).unwrap();
        assert_eq!(r.construct(identity(31)), Err(Error::Duplicate));
        r.initialize(t).unwrap();
        assert_eq!(r.phase(t), Ok(Phase::Ready));
        assert_eq!(r.initialize(t), Err(Error::WrongPhase));
        r.remove(t).unwrap();
        let b = r.backend();
        assert_eq!(
            &b.trace[b.trace.len() - 8..],
            &[
                "shutdown",
                "destroy_gpu",
                "destroy_base",
                "destroy_base",
                "destroy_base",
                "destroy_base",
                "release",
                "unregister"
            ]
        );
        let t2 = r.construct(identity(31)).unwrap();
        assert_ne!(t, t2);
        assert_eq!(r.remove(t), Err(Error::Stale));
        assert_eq!(r.construct(identity(32)), Err(Error::InvalidIndex));
    }
    #[test]
    fn tokens_are_registry_owned() {
        let mut a = Registry::new(TestBackend::default()).unwrap();
        let mut b = Registry::new(TestBackend::default()).unwrap();
        let ta = a.construct(identity(0)).unwrap();
        let tb = b.construct(identity(0)).unwrap();
        assert_eq!(b.remove(ta), Err(Error::Stale));
        assert_eq!(b.phase(tb), Ok(Phase::Constructed));
    }
}

pub mod bringup;

pub mod register_aperture;
pub mod registers;

pub mod gpu_arch;
pub mod gv100;
pub mod gv11b_acr;
pub mod gv11b_bringup;
pub mod gv11b_dvfs;
pub mod gv11b_fb;
pub mod gv11b_fw;
pub mod gv11b_gr;
