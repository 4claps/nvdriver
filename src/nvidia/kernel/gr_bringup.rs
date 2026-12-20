//! Direct bring-up level 7: the GV100 Graphics InitLocked producers (core
//! `gpu::gr_init`), Graphics StateLoad with the MemorySystem ZBC service
//! (core `gpu::gr_zbc` over `gr_load_sequence` and `memsys_zbc`) and Graphics
//! StateUnload (core `gpu::gr_unload`), between the host load and the host
//! unload of level 6. FECS and GPCCS are never started; no firmware is
//! loaded into them and the PMU is not involved.
//!
//! No Graphics, GraphicsManager, MemorySystem, OBJGMMU, OBJFUSE, OBJVBIOS,
//! Lpwr, Pmu or Falcon object exists in this graph. Every input comes from
//! one of: (a) hardware registers, including the VBIOS image read through
//! the PROM window, (b) the retained GPU software image and the registry
//! owners of this device, (c) the firmware container, (d) a GV100 value an
//! original-instruction oracle established, cited at its use (reports/
//! gpu-graphics-level-validation.json lists them). An input with none of
//! these makes the level refuse before its first register write.
//!
//! Order. Without a write: the VBIOS table of register overrides, the OBJBUS
//! geometry query and a dry pass of InitLocked (its one write withheld), from
//! which every refusal of the load and the unload is decided. Then
//! InitLocked, the load, a read-back of key registers, the unload and a
//! second read-back. A refusal or provider failure that only shows during
//! the load is logged and the unload still runs.
//!
//! Like the other levels this is hardware execution of verified bodies
//! outside the original initialization path: Graphics PreInitLocked, the
//! KernelGraphics stages and everything between InitLocked and StateLoad of
//! the original are not run.
use crate::{
    device_software,
    fifo_bringup::{Between, FIRST_OPEN_GPU_911},
    firmware_pack::{self, LoadedPack},
    gpu::{GpuLease, LockedGpuRegisters},
    nvdec_bringup::{Notes, Registry, Storage},
    registry::CompleteDwordRegistry,
    timeout_runtime::InitialNbsi,
};
use core::{ffi::c_void, hint::black_box};
use nv_rs_abi::NvStatus;
use nv_rs_core::{
    gpu::{
        clock_gating, clock_gating_providers as providers,
        firmware_unpack::{self, Workspace},
        gr_golden, gr_init, gr_level, gr_load_sequence as load, gr_netlist, gr_unload, gr_zbc,
        memsys_zbc,
        registers::RegisterIo,
        rom::PromSelection,
        rom_bit, rom_descriptors, RuntimeVariant,
    },
    mmu::{engine_discovery::EngineRecord, placement},
};

unsafe extern "C" {
    fn nv_rs_os_busy_us(microseconds: u32);
}

/// Note codes of this level. tools/run_hardware_first_open.py names them.
pub(crate) const NOTE_STAGE: u32 = 0x4752_0001;
/// Why the level refused: a `REFUSAL_*` value.
const NOTE_REFUSAL: u32 = 0x4752_0002;
/// With `REFUSAL_CORE`: `text_code` of the core routine's reason.
const NOTE_REFUSAL_TEXT: u32 = 0x4752_0003;
const NOTE_PMC_ENTRY: u32 = 0x4752_0004;
/// Image bytes 911, 52fc, 915, 917, 918, 919, 926, 90e, e00, 90c, 91d in
/// bits 0 to 10 and word 4de4 in bits 31:16.
const NOTE_GPU_BYTES: u32 = 0x4752_0005;
/// OBJBUS+300: GPC count, fuse GPC count, TPCs per GPC and OBJBUS+664, a
/// byte each from bit 0.
const NOTE_BUS: u32 = 0x4752_0006;
/// The first answer of fuse query 0xff000034 (register 0x21c1c).
const NOTE_FUSE_GPC_MASK: u32 = 0x4752_0007;
/// OBJVBIOS+438 as the BIT token gives it.
const NOTE_VBIOS_POINTER: u32 = 0x4752_0008;
/// `_nv000194rm`: version in bits 23:16 and entry count in 15:0, or
/// 0x8000_0000 with its status.
const NOTE_VBIOS_TABLE: u32 = 0x4752_0009;
/// InitLocked: the executed status, or 0x8000_0000 with a provider status.
const NOTE_INIT_STATUS: u32 = 0x4752_000a;
/// TPC counts of GPC 0 to 5 in four bits each, GPC 0 lowest.
const NOTE_TPC_COUNTS: u32 = 0x4752_000b;
/// The fuse TPC masks of GPC 0 to 3 (a byte each) and of GPC 4 and 5.
const NOTE_TPC_MASKS_LOW: u32 = 0x4752_000c;
const NOTE_TPC_MASKS_HIGH: u32 = 0x4752_000d;
/// GRinfo+544 (tile row offset) in bits 31:16, GRinfo+554 in 15:8, +560 in 7:0.
const NOTE_GRINFO: u32 = 0x4752_000e;
/// Bytes of netlist region 6.
const NOTE_NON_CTX_BYTES: u32 = 0x4752_000f;
/// The two OBJGMMU pages (+410, then +408) in 4 KiB pages.
const NOTE_BUFFER: u32 = 0x4752_0010;
/// `_nv033664rm`: the executed status, or 0x8000_0000 with a provider status.
const NOTE_LOAD_STATUS: u32 = 0x4752_0012;
/// The ZBC service's status, or 0xffff_ffff when the load did not reach it.
const NOTE_ZBC_STATUS: u32 = 0x4752_0013;
/// Wanted, done and allowed of the five feature steps, three bits each.
const NOTE_FEATURES: u32 = 0x4752_0014;
const NOTE_GRINFO_608: u32 = 0x4752_0015;
/// Register reads and writes of the load.
const NOTE_LOAD_READS: u32 = 0x4752_0016;
const NOTE_LOAD_WRITES: u32 = 0x4752_0017;
const NOTE_LOAD_US: u32 = 0x4752_0018;
/// Engine status queries in bits 15:0, those that answered busy in 31:16.
const NOTE_ENGINE_QUERIES: u32 = 0x4752_0019;
/// `_nv033671rm`: the executed status, or 0x8000_0000 with a provider status.
const NOTE_UNLOAD_STATUS: u32 = 0x4752_001a;
const NOTE_UNLOAD_READS: u32 = 0x4752_001b;
const NOTE_UNLOAD_WRITES: u32 = 0x4752_001c;
/// Why a provider stopped a core routine: a `STOP_*` value.
const NOTE_STOP: u32 = 0x4752_001d;
/// Reads and writes of the InitLocked pass that wrote.
const NOTE_INIT_ACCESSES: u32 = 0x4752_001e;
/// With `REFUSAL_REGISTER_WORD`: the register.
const NOTE_REJECTED_REGISTER: u32 = 0x4752_001f;
/// The image list: OBJVBIOS+1250 and +124c.
const NOTE_VBIOS_BASE: u32 = 0x4752_0020;
const NOTE_VBIOS_EXPANSION: u32 = 0x4752_0021;
/// Offset of the BIT header in the image.
const NOTE_VBIOS_BIT: u32 = 0x4752_0022;
/// Waits of the load: repeated polls (timeout checks) in bits 15:0, the
/// source line of the first in 27:16 (0x773, 0x82f and 0x861 are the three
/// per-TPC polls of `_nv031833rm`, `_nv031876rm` and `_nv031879rm`, 0xb3f the
/// idle wait) and reads of 0x40060c by the idle wait in 31:28. Each of them
/// is one register read more than the 349 of the traced load, whose every
/// poll was answered at the first read.
const NOTE_LOAD_WAITS: u32 = 0x4752_0023;
const NOTE_FIRMWARE: u32 = 0x4752_0030;
const NOTE_DIAGNOSTIC: u32 = 0x4752_00d0;
/// The unload did not complete: registers the load enabled may still be set.
const NOTE_ALARM: u32 = 0x4752_00ff;
/// Plus the index in `WATCHED`: the first value read during the load.
const NOTE_REGISTER: u32 = 0x4752_0100;
/// Plus the index in `READBACK`: the value after the load.
const NOTE_READBACK: u32 = 0x4752_0200;
/// Plus the index in `AFTER_UNLOAD`: the value after the unload.
const NOTE_AFTER_UNLOAD: u32 = 0x4752_0300;

/// Values of `NOTE_STAGE`.
const STAGE_GRAPHICS_DISABLED: u32 = 0xffff_0001;
const STAGE_REFUSED: u32 = 0xffff_0002;
/// Logged by the caller: the host load of level 6 did not complete.
pub(crate) const STAGE_NOT_RUN: u32 = 0xffff_0003;
const STAGE_FAILED: u32 = 0xffff_0004;
/// The level refused or failed after its first write; the unload ran.
const STAGE_STOPPED_AFTER_WRITES: u32 = 0xffff_0005;
const STAGE_COMPLETED: u32 = 0x0007_0000;

/// Values of `NOTE_REFUSAL`.
const REFUSAL_REGISTRY: u32 = 1;
const REFUSAL_FIRMWARE: u32 = 2;
const REFUSAL_STORAGE: u32 = 3;
/// The netlist record is missing, does not decode or has no region 6.
const REFUSAL_NETLIST: u32 = 4;
/// The PROM window did not give a VBIOS image with an image list and a BIT
/// header.
const REFUSAL_VBIOS_IMAGE: u32 = 5;
/// A BIT 'P' token `gr_level::bit_perf_table_438` does not reproduce.
const REFUSAL_VBIOS_TOKEN: u32 = 6;
/// The override table has entries (their application is not implemented),
/// more than 0x20 of them, or lies outside the image list.
const REFUSAL_VBIOS_TABLE: u32 = 7;
/// A GPU state byte the level does not accept: GPU+4de4, +90c, +e00, +90e,
/// GPU+cac other than 0x20, or the platform words GPU+d2c and +d30.
const REFUSAL_GPU_STATE: u32 = 8;
/// A core routine named an original branch it does not reproduce;
/// `NOTE_REFUSAL_TEXT` follows.
const REFUSAL_CORE: u32 = 9;
/// InitLocked would end with a non-zero status; `NOTE_INIT_STATUS` has it.
const REFUSAL_INIT_STATUS: u32 = 10;
/// A register read failed or a provider stopped before the first write.
const REFUSAL_PROVIDER: u32 = 11;
/// A registry key that changes the Graphics state the load reads.
const REFUSAL_REGISTRY_KEY: u32 = 12;
/// A register read before the first write returned the PRI error signature
/// (0xbadXXXXX); `NOTE_REJECTED_REGISTER` names the first such register.
const REFUSAL_REGISTER_WORD: u32 = 13;

/// Values of `NOTE_STOP`.
const STOP_CLOCK_SERVICE: u32 = 1;
/// `_nv033702rm`: asked for only with unload flag bit 0.
const STOP_CONTEXT_UNLOAD: u32 = 2;
/// `Io::zbc_tables`: `gr_zbc::load` answers it itself.
const STOP_ZBC_SERVICE: u32 = 3;
const STOP_REGISTER: u32 = 4;

const PMC_ENABLE: u32 = 0x200;
/// What `load::wait_idle` reads only when 0x409b00 has bit 31 set.
const IDLE_PENDING: u32 = 0x40_060c;
const PMC_ENABLE_GRAPHICS: u32 = 0x1000;
/// The engine descriptor of Graphics instance 0.
const GRAPHICS_DESCRIPTOR: u32 = 0xd334_df00;
/// The descriptor of the netlist record in the container (core `wpr_blob`).
const NETLIST: u32 = 0x114_8528;
/// Jtag+108: object creation `_nv006537rm` stores 1 for chip HAL 0x23
/// (reports/gpu-lsfm-mask-validation.json).
const GV100_JTAG_108: bool = true;
/// Capacity of the image list (six images on the traced board; a longer
/// list is refused by the parser).
const MAX_IMAGES: usize = 7;

/// Registers whose first value read during the load is logged.
static WATCHED: [u32; 20] = [
    0x40_0500, 0x10_0c80, 0x10_0cc8, 0x10_0ccc, 0x10_0cc4, 0x41_88b0, 0x40_0700, 0x3080, 0x2640,
    0x40_9b00, 0x40_9044, 0x50_3018, 0x10_0800, 0x10_0804, 0x12_006c, 0x50_0c50, 0x40_9660,
    0x17_e338, 0x41_9b30, 0x41_88a4,
];
/// Registers logged after the load.
static READBACK: [u32; 26] = [
    0x40_0500, 0x40_0100, 0x40_013c, 0x40_0138, 0x40_0130, 0x40_0118, 0x40_0108, 0x40_0124,
    0x40_9c24, 0x10_0cc4, 0x10_0cc8, 0x10_0ccc, 0x41_8880, 0x41_88b0, 0x41_88b4, 0x41_88b8,
    0x50_0914, 0x50_0910, 0x50_0918, 0x41_bfd4, 0x41_81d0, 0x41_88a4, 0x17_e338, 0x40_9b00,
    0x40_0700, 0x200,
];
/// Registers logged after the unload.
static AFTER_UNLOAD: [u32; 16] = [
    0x40_0500, 0x40_0100, 0x40_013c, 0x40_0138, 0x40_0130, 0x40_0118, 0x40_011c, 0x40_0134,
    0x40_0124, 0x40_9c24, 0x40_9048, 0x41_a048, 0x50_4508, 0x50_2c90, 0x41_0204, 0x200,
];

/// A core routine's reason as a note value: FNV-1a over its bytes. The run
/// tool computes the same over the reasons in the core sources.
fn text_code(text: &str) -> u32 {
    let mut hash = 0x811c_9dc5u32;
    for byte in text.bytes() {
        hash = (hash ^ u32::from(byte)).wrapping_mul(0x0100_0193);
    }
    hash
}

fn status_code(result: Result<NvStatus, NvStatus>) -> u32 {
    match result {
        Ok(status) => status.0,
        Err(status) => 0x8000_0000 | status.0 & 0x0fff_ffff,
    }
}

/// What the retained software graph supplies.
struct Software {
    default_us: u32,
    image_911: bool,
    gpu_52fc: bool,
    gpu_915: bool,
    gpu_917: bool,
    gpu_918: bool,
    gpu_919: bool,
    gpu_926: bool,
    gpu_90e: bool,
    gpu_e00: bool,
    gpu_90c: bool,
    gpu_91d: bool,
    gpu_4de4: u16,
    gpu_cac: u32,
    gpu_d2c: u32,
    gpu_d30: u32,
    overrides: Result<providers::RegistryOverrides, NvStatus>,
    /// RMDisableZBCDefaultLoad and RMZcullEqualScreenDistOnFS.
    keys: Result<[Option<u32>; 2], NvStatus>,
}

#[inline(never)]
fn software(lease: &GpuLease, guard: &mut LockedGpuRegisters) -> Result<Software, i32> {
    let pci = guard.pci_token();
    unsafe {
        device_software::with(lease, guard, |mut view| {
            let default_us = view
                .with_timeout_data(|data| data.default_us)
                .map_err(|_| -95)?;
            let mut software = view.parent.with_image(|image| {
                let dword = |at: usize| {
                    image
                        .get(at..at + 4)
                        .map(|bytes| u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
                };
                let byte = |at: usize| image.get(at).is_some_and(|value| *value != 0);
                Software {
                    default_us,
                    image_911: byte(0x911),
                    gpu_52fc: byte(0x52fc),
                    gpu_915: byte(0x915),
                    gpu_917: byte(0x917),
                    gpu_918: byte(0x918),
                    gpu_919: byte(0x919),
                    gpu_926: byte(0x926),
                    gpu_90e: byte(0x90e),
                    gpu_e00: byte(0xe00),
                    gpu_90c: byte(0x90c),
                    gpu_91d: byte(0x91d),
                    gpu_4de4: u16::from_le_bytes([image[0x4de4], image[0x4de5]]),
                    gpu_cac: dword(0xcac).unwrap_or(0),
                    gpu_d2c: dword(0xd2c).unwrap_or(0),
                    gpu_d30: dword(0xd30).unwrap_or(0),
                    overrides: Err(NvStatus::NOT_SUPPORTED),
                    keys: Err(NvStatus::NOT_SUPPORTED),
                }
            })?;
            let mut nbsi = InitialNbsi(view.platform);
            let mut registry = Registry {
                complete: CompleteDwordRegistry::new(view.registry, view.parent, &mut nbsi),
                notes: Notes(pci),
            };
            software.overrides = providers::read_registry_overrides(&mut registry, false, false);
            // MemorySystem PreInitUnlocked _nv045897rm stores the first at
            // MemorySystem+8cb1. The second is the only one of the 83 keys of
            // the Graphics constructors and InitLocked that changes the state
            // the load reads (reports/gpu-graphics-init-validation.json).
            software.keys = (|| {
                Ok([
                    registry.dword("RMDisableZBCDefaultLoad")?,
                    registry.dword("RMZcullEqualScreenDistOnFS")?,
                ])
            })();
            Ok(software)
        })
    }
    .map_err(|error| error.kernel)?
}

/// Values the register accesses showed, for the notes.
#[derive(Default)]
struct Observed {
    /// First values of the `WATCHED` registers, and which of them were read.
    first: [u32; WATCHED.len()],
    first_seen: u32,
    reads: u32,
    writes: u32,
    queries: u32,
    busy: u32,
    fuse_mask: Option<u32>,
    /// The first register that read with the PRI error signature while
    /// writes were withheld.
    rejected: Option<u32>,
    stop: u32,
    /// Timeout checks since `begin`, and the source line of the first.
    polls: u32,
    first_poll_line: u32,
    /// Reads of 0x40060c since `begin`.
    pending_reads: u32,
}

struct GrIo<'a> {
    registers: &'a mut LockedGpuRegisters,
    notes: Notes,
    records: &'a [EngineRecord],
    words: providers::FeatureWords,
    record: providers::FeatureRecord,
    gpu_6d41: bool,
    gpu_4de4: bool,
    gpc_count: u32,
    vbios: Result<load::Overrides, NvStatus>,
    default_us: u32,
    deadline_ns: u64,
    /// Set: writes are counted and not made.
    dry: bool,
    observed: Observed,
}

impl GrIo<'_> {
    fn stop<T>(&mut self, reason: u32) -> Result<T, NvStatus> {
        if self.observed.stop == 0 {
            self.observed.stop = reason;
        }
        Err(NvStatus::NOT_SUPPORTED)
    }
    fn begin(&mut self, dry: bool) {
        self.dry = dry;
        self.observed.reads = 0;
        self.observed.writes = 0;
        self.observed.stop = 0;
        self.observed.polls = 0;
        self.observed.first_poll_line = 0;
        self.observed.pending_reads = 0;
    }
}

impl RegisterIo for GrIo<'_> {
    fn read32(&mut self, offset: u32) -> Result<u32, NvStatus> {
        let value = match RegisterIo::read32(self.registers, offset) {
            Ok(value) => value,
            Err(_) => return self.stop(STOP_REGISTER),
        };
        self.observed.reads += 1;
        if offset == IDLE_PENDING {
            self.observed.pending_reads += 1;
        }
        if self.dry && value >> 20 == 0xbad {
            self.observed.rejected.get_or_insert(offset);
        }
        if let Some(index) = WATCHED.iter().position(|&watched| watched == offset) {
            if self.observed.first_seen >> index & 1 == 0 {
                self.observed.first_seen |= 1 << index;
                self.observed.first[index] = value;
            }
        }
        Ok(value)
    }
    fn write32(&mut self, offset: u32, value: u32) -> Result<(), NvStatus> {
        self.observed.writes += 1;
        if self.dry {
            return Ok(());
        }
        match RegisterIo::write32(self.registers, offset, value) {
            Ok(()) => Ok(()),
            Err(_) => self.stop(STOP_REGISTER),
        }
    }
}

impl gr_level::FuseDiagnostics for GrIo<'_> {
    fn jtag_asserted(&mut self) -> Result<(), NvStatus> {
        self.notes.note(NOTE_DIAGNOSTIC, 0x8e);
        Ok(())
    }
}

impl gr_level::FalconIo for GrIo<'_> {
    fn delay_us(&mut self, microseconds: u32) -> Result<(), NvStatus> {
        unsafe { nv_rs_os_busy_us(microseconds) };
        Ok(())
    }
}

impl gr_init::Io for GrIo<'_> {
    type Unavailable = NvStatus;
    fn read(&mut self, offset: u32) -> Result<u32, NvStatus> {
        self.read32(offset)
    }
    fn write(&mut self, offset: u32, value: u32) -> Result<(), NvStatus> {
        self.write32(offset, value)
    }
    /// OBJFUSE+118 _nv029006rm: id 0xff000034 is fuse word 0xc1c, status 0.
    fn fuse_query(&mut self, id: u32) -> Result<Result<u32, NvStatus>, NvStatus> {
        if id != gr_level::FUSE_GPC_MASK_ID {
            return Err(NvStatus::NOT_SUPPORTED);
        }
        let gpu_4de4 = self.gpu_4de4;
        let value = gr_level::fuse_gpc_mask(self, gpu_4de4, GV100_JTAG_108)?;
        self.observed.fuse_mask.get_or_insert(value);
        Ok(Ok(value))
    }
    /// OBJFUSE+100 _nv029045rm.
    fn fuse_read(&mut self, offset: u32) -> Result<u32, NvStatus> {
        let gpu_4de4 = self.gpu_4de4;
        gr_level::fuse_read(self, gpu_4de4, GV100_JTAG_108, offset)
    }
}

impl load::Io for GrIo<'_> {
    type Unavailable = NvStatus;
    fn read(&mut self, offset: u32) -> Result<u32, NvStatus> {
        self.read32(offset)
    }
    fn write(&mut self, offset: u32, value: u32) -> Result<(), NvStatus> {
        self.write32(offset, value)
    }
    /// As at the lower levels: the default interval on the Linux monotonic
    /// clock, without the thread-state timeout and the flags of _nv059509rm.
    fn timeout_start(&mut self) -> Result<(), NvStatus> {
        self.deadline_ns = crate::clock::LinuxClock
            .monotonic_ns()
            .saturating_add(u64::from(self.default_us) * 1000);
        Ok(())
    }
    fn timeout_check(&mut self, line: u32) -> Result<NvStatus, NvStatus> {
        if self.observed.polls == 0 {
            self.observed.first_poll_line = line;
        }
        self.observed.polls += 1;
        Ok(
            if crate::clock::LinuxClock.monotonic_ns() < self.deadline_ns {
                NvStatus::OK
            } else {
                load::TIMEOUT
            },
        )
    }
    fn yield_now(&mut self) -> Result<(), NvStatus> {
        Ok(())
    }
    /// _nv027871rm on this GPU's engine table.
    fn engine_busy(&mut self) -> Result<Result<bool, NvStatus>, NvStatus> {
        let records = self.records;
        let answer = gr_level::engine_busy(self, records, GRAPHICS_DESCRIPTOR)?;
        self.observed.queries += 1;
        if answer == Ok(true) {
            self.observed.busy += 1;
        }
        Ok(answer)
    }
    fn idle_wait_trace(&mut self) -> Result<(), NvStatus> {
        Ok(())
    }
    fn idle_timeout_dump(&mut self) -> Result<(), NvStatus> {
        self.notes.note(NOTE_DIAGNOSTIC, 0xb2f);
        Ok(())
    }
    /// _nv000194rm on the image read before the first write.
    fn vbios_overrides(&mut self) -> Result<Result<load::Overrides, NvStatus>, NvStatus> {
        Ok(self.vbios)
    }
    fn zbc_tables(&mut self, _argument: u32) -> Result<(), NvStatus> {
        self.stop(STOP_ZBC_SERVICE)
    }
    /// _nv042917rm(gpu, Lpwr+11c0 object, 0, 2). The object's dword +e0 is
    /// zero on a GV100 from the Lpwr constructor on (core
    /// `gr_level::pg_controls`: the Pmu byte +5de is never set), so the query
    /// is false whatever its feature word holds.
    fn lpwr_feature_supported(&mut self) -> Result<bool, NvStatus> {
        match gr_level::pg_controls(true, false) {
            Some(controls) => Ok(gr_level::lpwr_feature_supported(
                controls,
                gr_level::PG_CONTROL_0_FEATURES,
                0,
                2,
            )),
            None => Err(NvStatus::NOT_SUPPORTED),
        }
    }
}

impl load::LoadIo for GrIo<'_> {
    fn report_init_error(&mut self, status: NvStatus) -> Result<(), NvStatus> {
        self.notes.note(NOTE_DIAGNOSTIC, status.0);
        Ok(())
    }
    /// _nv027641rm: no register access on a GV100 Falcon as constructed; its
    /// status (`gr_level::FALCON_LOAD_STATUS`) is not tested by the caller.
    fn fecs_027641(&mut self) -> Result<(), NvStatus> {
        Ok(())
    }
    /// GPCCS+80 _nv029884rm: the same routine on the GPCCS Falcon.
    fn gpccs_method_80(&mut self) -> Result<(), NvStatus> {
        Ok(())
    }
    /// _nv033505rm with the providers of level 6 and the Graphics register
    /// object: on this board a table offset is its BAR0 offset (reports/
    /// gpu-clock-gating-providers-validation.json).
    fn clock_gating_033505(&mut self) -> Result<(), NvStatus> {
        let inputs = clock_gating::Inputs {
            gpu_22c8: Some(providers::GV100_OBJECT_22C8),
            gpu_6d41: self.gpu_6d41,
        };
        let graphics = clock_gating::GraphicsInputs {
            gr_160c: true,
            gr_1596: false,
        };
        clock_gating::graphics_clock_gating(self, inputs, graphics).map(|_| ())
    }
}

impl gr_unload::UnloadIo for GrIo<'_> {
    fn fecs_027643(&mut self, _flags: u32) -> Result<NvStatus, NvStatus> {
        gr_level::falcon_unload(self, gr_level::FECS_BASE)
    }
    fn gpccs_method_88(&mut self, _flags: u32) -> Result<NvStatus, NvStatus> {
        gr_level::falcon_unload(self, gr_level::GPCCS_BASE)
    }
    fn fecs_context_unload_033702(&mut self) -> Result<(), NvStatus> {
        self.stop(STOP_CONTEXT_UNLOAD)
    }
}

impl clock_gating::Services for GrIo<'_> {
    fn feature_state(&mut self, feature: u32, descriptor: u32) -> Result<u32, NvStatus> {
        providers::feature_state(
            &mut self.notes,
            &self.words,
            &mut self.record,
            feature,
            descriptor,
        )
    }
    fn record_feature(
        &mut self,
        feature: u32,
        descriptor: u32,
        flag: bool,
    ) -> Result<(), NvStatus> {
        providers::record_feature(&mut self.notes, &mut self.record, feature, descriptor, flag)
    }
    /// Graphics instance 0.
    fn graphics_select(&mut self) -> Result<(), NvStatus> {
        Ok(())
    }
    fn graphics_write32(&mut self, offset: u32, value: u32) -> Result<(), NvStatus> {
        self.write32(offset, value)
    }
    // Bytes 269 and 280 of the GPU+22c8 object are clear on a GV100, so none
    // of the following four is reached.
    fn nv042890(&mut self) -> Result<bool, NvStatus> {
        self.stop(STOP_CLOCK_SERVICE)
    }
    fn nv042924(&mut self) -> Result<(), NvStatus> {
        self.stop(STOP_CLOCK_SERVICE)
    }
    fn nv042925(&mut self) -> Result<(), NvStatus> {
        self.stop(STOP_CLOCK_SERVICE)
    }
    fn child_slot_118(&mut self, _flag: bool) -> Result<(), NvStatus> {
        self.stop(STOP_CLOCK_SERVICE)
    }
    fn child_slot_178(&mut self, _offset: u32) -> Result<bool, NvStatus> {
        self.stop(STOP_CLOCK_SERVICE)
    }
    /// Graphics+c78 _nv032989rm: the GPC count of the GraphicsManager record.
    fn graphics_slot_c78(&mut self) -> Result<u32, NvStatus> {
        Ok(self.gpc_count)
    }
    /// Reached only with Graphics+1596, which the GV100 initializer clears.
    fn graphics_slot_1038(&mut self) -> Result<(), NvStatus> {
        self.stop(STOP_CLOCK_SERVICE)
    }
}

/// `_nv000194rm` for this board: the VBIOS image through the PROM window
/// (reads only), its image list (core `rom_descriptors`), the BIT header
/// (core `rom_bit`), the 'P' token and the table (core `gr_level`).
///
/// The original reads its own copy of the image, of the length its
/// acquisition `_nv059933rm` stored; that length is not established here, so
/// the image is taken as far as the image list reaches and a table read
/// past that end is refused instead of answered with the original's status.
#[inline(never)]
fn vbios_overrides(
    lease: &GpuLease,
    guard: &mut LockedGpuRegisters,
    notes: &Notes,
    image: &Storage,
    bytes: usize,
) -> Result<Result<load::Overrides, NvStatus>, u32> {
    let (architecture, implementation) = lease.identity().map_err(|_| REFUSAL_VBIOS_IMAGE)?;
    let source = PromSelection::select(architecture, implementation, RuntimeVariant::PfMonolithic)
        .map_err(|_| REFUSAL_VBIOS_IMAGE)?;
    // Exclusively owned, `bytes` long and zeroed, until the caller drops it.
    let image =
        unsafe { core::slice::from_raw_parts_mut(image.pointer.cast::<u8>().as_ptr(), bytes) };
    source
        .capture(guard, image)
        .map_err(|_| REFUSAL_VBIOS_IMAGE)?;
    // Borrowed where the parser returned it: moving the list would call the
    // compiler's copy routine.
    let parsed = rom_descriptors::parse_owned_gv100::<MAX_IMAGES>(image);
    let Ok(list) = &parsed else {
        return Err(REFUSAL_VBIOS_IMAGE);
    };
    let mut end = 0u32;
    for entry in list.entries() {
        end = end.max(entry.relative_offset.saturating_add(entry.bytes));
    }
    let (expansion, base) = gr_level::vbios_expansion(
        list.entries()
            .iter()
            .map(|entry| (entry.relative_offset, entry.bytes, entry.code_type)),
    );
    notes.note(NOTE_VBIOS_BASE, base);
    notes.note(NOTE_VBIOS_EXPANSION, expansion);
    let Some(image) = image.get(..end as usize) else {
        return Err(REFUSAL_VBIOS_IMAGE);
    };
    let bit = match rom_bit::locate(image, 0) {
        Ok(found) if found.status == NvStatus::OK => found.offset,
        _ => return Err(REFUSAL_VBIOS_IMAGE),
    };
    notes.note(NOTE_VBIOS_BIT, bit);
    let Some(pointer) = gr_level::bit_perf_table_438(image, bit) else {
        return Err(REFUSAL_VBIOS_TOKEN);
    };
    notes.note(NOTE_VBIOS_POINTER, pointer);
    let pointers = gr_level::VbiosPointers {
        table_438: pointer,
        expansion_124c: expansion,
        base_1250: base,
    };
    match gr_level::vbios_overrides(image, pointers) {
        Ok(Ok(table)) => {
            notes.note(
                NOTE_VBIOS_TABLE,
                (table.version & 0xff) << 16 | table.count & 0xffff,
            );
            // _nv033629rm applies entries of a version 0x20 table through
            // Graphics+10b8, which is not implemented.
            if table.version >= 0x20 && table.count != 0 {
                return Err(REFUSAL_VBIOS_TABLE);
            }
            Ok(Ok(load::Overrides {
                version: table.version,
                count: table.count,
            }))
        }
        Ok(Err(status)) => {
            notes.note(NOTE_VBIOS_TABLE, 0x8000_0000 | status.0);
            if status == gr_level::OUT_OF_IMAGE {
                return Err(REFUSAL_VBIOS_TABLE);
            }
            Ok(Err(status))
        }
        Err(_) => Err(REFUSAL_VBIOS_TABLE),
    }
}

/// Netlist region 6 (sw_non_ctx_load) plus the golden-context init regions
/// (4, 5, 7, 0x1c) of the container's netlist record, decoded into `netlist`.
#[inline(never)]
fn non_ctx_load<'a>(
    firmware: &Result<LoadedPack, firmware_pack::Error>,
    notes: &Notes,
    netlist: &'a mut [u8],
    workspace: &mut Workspace,
) -> Result<(&'a [u8], gr_golden::GoldenRegions<'a>), u32> {
    let pack = match firmware {
        Ok(loaded) => loaded.pack().map_err(|_| REFUSAL_FIRMWARE)?,
        Err(firmware_pack::Error::Request(error)) => {
            notes.note(NOTE_FIRMWARE, *error as u32);
            return Err(REFUSAL_FIRMWARE);
        }
        Err(firmware_pack::Error::Format(_)) => return Err(REFUSAL_FIRMWARE),
    };
    let record = pack.descriptor(NETLIST).ok_or(REFUSAL_NETLIST)?;
    let bytes = record.header.decoded_size as usize;
    let output = netlist.get_mut(..bytes).ok_or(REFUSAL_NETLIST)?;
    firmware_unpack::unpack(
        record.header,
        record.stored,
        output,
        workspace,
        firmware_unpack::Limits {
            max_output: bytes,
            max_blocks: 4096,
            max_symbols: 1 << 24,
        },
    )
    .map_err(|_| REFUSAL_NETLIST)?;
    let output: &'a [u8] = output;
    let parsed = gr_netlist::Netlist::parse(
        output,
        gr_netlist::Limits {
            max_bytes: bytes,
            max_regions: 4096,
        },
    )
    .map_err(|_| REFUSAL_NETLIST)?;
    let region = parsed.get(6).ok_or(REFUSAL_NETLIST)?.bytes;
    let golden = gr_golden::GoldenRegions {
        sw_bundle_init: parsed.get(4).map_or(&[], |r| r.bytes),
        sw_ctx_load: parsed.get(5).map_or(&[], |r| r.bytes),
        sw_method_init: parsed.get(7).map_or(&[], |r| r.bytes),
        sw_veid_bundle_init: parsed.get(0x1c).map_or(&[], |r| r.bytes),
        gpc_tpc_counts: [0; 32],
        gpc_count: 0,
        tpc_count: 0,
    };
    notes.note(NOTE_NON_CTX_BYTES, region.len() as u32);
    Ok((region, golden))
}

/// Size of the storage for the decoded netlist (126,472 bytes in the
/// container of this driver version).
const NETLIST_BYTES: usize = 0x2_0000;

/// The core calls on their own frames.
#[inline(never)]
fn run_init(
    io: &mut GrIo<'_>,
    bus: &gr_init::Bus,
    prepared: &mut gr_init::Prepared,
) -> Result<Result<(), NvStatus>, gr_init::Error<NvStatus>> {
    prepared.init_locked(io, bus, &gr_init::GV100)
}
#[inline(never)]
fn run_load(
    io: &mut GrIo<'_>,
    inputs: &load::Inputs<'_>,
    zbc: &gr_zbc::Zbc,
    tables: &mut memsys_zbc::Tables,
) -> Result<Option<gr_zbc::Completed>, load::Error<NvStatus>> {
    gr_zbc::load(io, inputs, zbc, tables, 0, false)
}
#[inline(never)]
fn run_unload(
    io: &mut GrIo<'_>,
    inputs: &gr_unload::Inputs<'_>,
) -> Result<Option<gr_unload::Unloaded>, load::Error<NvStatus>> {
    gr_unload::unload(io, inputs, 0, false)
}

fn refuse(notes: &Notes, reason: u32) -> Result<(), i32> {
    notes.note(NOTE_REFUSAL, reason);
    notes.note(NOTE_STAGE, STAGE_REFUSED);
    Err(-95)
}

fn refuse_text(notes: &Notes, text: &'static str) -> Result<(), i32> {
    notes.note(NOTE_REFUSAL_TEXT, text_code(text));
    refuse(notes, REFUSAL_CORE)
}

/// What a level above gets while Graphics is loaded.
pub(crate) struct Loaded<'a> {
    /// The Graphics state InitLocked produced.
    pub(crate) prepared: &'a gr_init::Prepared,
    /// The GPC count of the OBJBUS geometry query (Graphics+c78).
    pub(crate) gpc_count: u32,
    /// Netlist per-context init regions for FECS golden context creation.
    pub(crate) golden: gr_golden::GoldenRegions<'a>,
}

/// Runtime GR reset + StateLoad reloader (`_nv033468rm` + `_nv033298rm`) for RC recovery.
pub(crate) struct GrReloadState<'a> {
    records: &'a [EngineRecord],
    words: providers::FeatureWords,
    record: providers::FeatureRecord,
    gpu_6d41: bool,
    gpu_4de4: bool,
    gpc_count: u32,
    vbios: Result<load::Overrides, NvStatus>,
    default_us: u32,
    prepared: &'a gr_init::Prepared,
    environment: &'a gr_init::Environment<'a>,
    zbc: &'a gr_zbc::Zbc,
    tables: &'a mut memsys_zbc::Tables,
}

impl GrReloadState<'_> {
    /// Exact 580.178.04 `_nv033468rm` (`NV_PMC_ENABLE` bit 12 off/on) + FB flush +
    /// `_nv033298rm` (`gr_zbc::load`).
    #[inline(never)]
    pub(crate) fn reset_and_reload(&mut self, registers: &mut LockedGpuRegisters) -> bool {
        const GR_RESET_MASK: u32 = 0x1000; // GR0 bit 12
        let Ok(pmc) = RegisterIo::read32(registers, 0x200) else {
            return false;
        };
        if pmc == u32::MAX {
            return false;
        }
        if RegisterIo::write32(registers, 0x200, pmc & !GR_RESET_MASK).is_err() {
            return false;
        }
        let _ = RegisterIo::read32(registers, 0x200);
        unsafe { nv_rs_os_busy_us(1000) };
        if RegisterIo::write32(registers, 0x200, pmc | GR_RESET_MASK).is_err() {
            return false;
        }
        let _ = RegisterIo::read32(registers, 0x200);
        unsafe { nv_rs_os_busy_us(1000) };
        let _ = RegisterIo::write32(registers, 0x7_0000, 1);
        for _ in 0..10_000 {
            let v = RegisterIo::read32(registers, 0x7_0000).unwrap_or(u32::MAX);
            if v == u32::MAX || v & 1 == 0 {
                break;
            }
        }
        let pci = registers.pci_token();
        let mut gr_io = GrIo {
            registers,
            notes: Notes(pci),
            records: self.records,
            words: self.words,
            record: self.record,
            gpu_6d41: self.gpu_6d41,
            gpu_4de4: self.gpu_4de4,
            gpc_count: self.gpc_count,
            vbios: self.vbios,
            default_us: self.default_us,
            deadline_ns: 0,
            dry: false,
            observed: Observed::default(),
        };
        self.tables.reset();
        let inputs = self.prepared.inputs(&gr_init::GV100, self.environment);
        matches!(
            run_load(&mut gr_io, &inputs, self.zbc, self.tables),
            Ok(Some(completed)) if completed.loaded.status == NvStatus::OK
        )
    }
}

/// A level that runs while Graphics is loaded: after a StateLoad that
/// completed and before StateUnload (level 9, which starts FECS and GPCCS).
/// Whatever it does or fails to do, StateUnload follows; its Falcon
/// functions make the same accesses on a started Falcon as on one that was
/// never started (reports/gpu-falcon-ls-start-validation.json, rows U).
pub(crate) trait WhileLoaded {
    fn run(
        &mut self,
        guard: &mut LockedGpuRegisters,
        loaded: &Loaded<'_>,
        reload: &mut GrReloadState<'_>,
    );
}

/// What the level needs besides the registers and the engine table.
pub(crate) struct Level<'a> {
    pub(crate) lease: &'a GpuLease,
    pub(crate) firmware: &'a Result<LoadedPack, firmware_pack::Error>,
    /// OBJGMMU+410 ("MMU write") and +408 ("MMU read"): the two 64 KiB pages
    /// of the placement, which this level names in registers and never
    /// writes.
    pub(crate) buffers: [u64; 2],
    pub(crate) result: Option<Result<(), i32>>,
    /// The level above, if any (level 7 has none).
    pub(crate) while_loaded: Option<&'a mut dyn WhileLoaded>,
}

impl<'a> Level<'a> {
    pub(crate) fn new(
        lease: &'a GpuLease,
        firmware: &'a Result<LoadedPack, firmware_pack::Error>,
        computed: &placement::Placement,
    ) -> Self {
        Self {
            lease,
            firmware,
            buffers: [computed.mmu_write_page, computed.mmu_read_page],
            result: None,
            while_loaded: None,
        }
    }
}

impl Between for Level<'_> {
    fn run(
        &mut self,
        guard: &mut LockedGpuRegisters,
        records: &[EngineRecord],
        _heap: &placement::InternalHeap<4>,
    ) {
        self.result = Some(run(self, guard, records));
    }
}

/// Level 7 was asked for but the host load of level 6 did not complete.
pub(crate) fn not_run(pci: *mut c_void) {
    Notes(pci).note(NOTE_STAGE, STAGE_NOT_RUN);
}

/// Level 7, with the host loaded. `records` is the engine table of level 6.
#[inline(never)]
pub(crate) fn run(
    level: &mut Level<'_>,
    guard: &mut LockedGpuRegisters,
    records: &[EngineRecord],
) -> Result<(), i32> {
    let notes = Notes(guard.pci_token());
    let entry = guard.read(PMC_ENABLE)?;
    notes.note(NOTE_PMC_ENTRY, entry);
    if entry == u32::MAX {
        notes.note(NOTE_STAGE, STAGE_GRAPHICS_DISABLED);
        return Err(-5);
    }
    if entry & PMC_ENABLE_GRAPHICS == 0 {
        notes.note(NOTE_STAGE, STAGE_GRAPHICS_DISABLED);
        return Err(-95);
    }
    // If a previous killed process left PGRAPH stuck mid-exception (e.g. gr_intr != 0 or
    // PGRAPH_STATUS != 0) across a module reload, perform the exact `_nv033468rm`
    // `NV_PMC_ENABLE` bit 12 reset + FB flush before `level_body` loads fresh GR state.
    let stale_gr_st = guard.read(0x40_0700).unwrap_or(0);
    let stale_gr_intr = guard.read(0x40_0100).unwrap_or(0);
    let stale_eng = guard.read(0x2640).unwrap_or(0);
    if (stale_gr_st != 0 && stale_gr_st != u32::MAX)
        || (stale_gr_intr != 0 && stale_gr_intr != u32::MAX)
        || (stale_eng != u32::MAX && (stale_eng & 0x8000_0000) != 0)
    {
        let _ = guard.write(PMC_ENABLE, entry & !PMC_ENABLE_GRAPHICS);
        let _ = guard.read(PMC_ENABLE);
        unsafe { nv_rs_os_busy_us(1000) };
        let _ = guard.write(PMC_ENABLE, entry | PMC_ENABLE_GRAPHICS);
        let _ = guard.read(PMC_ENABLE);
        unsafe { nv_rs_os_busy_us(1000) };
        let _ = guard.write(0x7_0000, 1);
        for _ in 0..10_000 {
            let v = guard.read(0x7_0000).unwrap_or(u32::MAX);
            if v == u32::MAX || v & 1 == 0 {
                break;
            }
        }
    }
    // GV100 HUB MMU fault status; absent on pre-Pascal (GM10x PRI timeout), so skip there.
    let chip = (guard.read(0).unwrap_or(0) >> 20) & 0x1ff;
    let fstat = if chip >= 0x130 { guard.read(0x10_0e60).unwrap_or(0) } else { 0 };
    if fstat != 0 && fstat != u32::MAX {
        let _ = guard.write(0x10_0e60, 0x8000_0000);
    }
    let software = software(level.lease, guard)?;
    notes.note(
        NOTE_GPU_BYTES,
        u32::from(software.image_911)
            | u32::from(software.gpu_52fc) << 1
            | u32::from(software.gpu_915) << 2
            | u32::from(software.gpu_917) << 3
            | u32::from(software.gpu_918) << 4
            | u32::from(software.gpu_919) << 5
            | u32::from(software.gpu_926) << 6
            | u32::from(software.gpu_90e) << 7
            | u32::from(software.gpu_e00) << 8
            | u32::from(software.gpu_90c) << 9
            | u32::from(software.gpu_91d) << 10
            | u32::from(software.gpu_4de4) << 16,
    );
    let (Ok(overrides), Ok(keys)) = (software.overrides, software.keys) else {
        return refuse(&notes, REFUSAL_REGISTRY);
    };
    // Graphics+15ca (the load refuses it); the key's other effects on the
    // geometry are not reproduced either.
    if keys[1].is_some_and(|value| value != 0) {
        return refuse(&notes, REFUSAL_REGISTRY_KEY);
    }
    // GPU+4de4: the fuse functions answer without the registers. GPU+90c:
    // the ZBC service replays instead of loading. GPU+cac: a multi-GPU
    // broadcast. GPU+d2c/+d30: extra GPC writes on some platforms.
    if software.gpu_4de4 != 0
        || software.gpu_90c
        || software.gpu_cac != 0x20
        || (software.gpu_d2c == 10 && software.gpu_d30 == 1)
    {
        return refuse(&notes, REFUSAL_GPU_STATE);
    }
    level_body(level, guard, records, &notes, &software, overrides, keys[0])
}

/// The storage of the level.
struct Buffers {
    netlist: Storage,
    workspace: Storage,
    image: Storage,
    prepared: Storage,
    tables: Storage,
}

impl Buffers {
    fn new() -> Option<Self> {
        Some(Self {
            netlist: Storage::zeroed(NETLIST_BYTES)?,
            workspace: Storage::zeroed(core::mem::size_of::<Workspace>())
                .filter(|storage| storage.aligned_for::<Workspace>())?,
            image: Storage::zeroed(nv_rs_core::gpu::rom::GV100_MAX_BYTES)?,
            prepared: Storage::zeroed(core::mem::size_of::<gr_init::Prepared>())
                .filter(|storage| storage.aligned_for::<gr_init::Prepared>())?,
            tables: Storage::zeroed(core::mem::size_of::<memsys_zbc::Tables>())
                .filter(|storage| storage.aligned_for::<memsys_zbc::Tables>())?,
        })
    }
}

#[inline(never)]
fn level_body(
    level: &mut Level<'_>,
    guard: &mut LockedGpuRegisters,
    records: &[EngineRecord],
    notes: &Notes,
    software: &Software,
    overrides: providers::RegistryOverrides,
    disable_default_load: Option<u32>,
) -> Result<(), i32> {
    let Some(buffers) = Buffers::new() else {
        notes.note(NOTE_REFUSAL, REFUSAL_STORAGE);
        notes.note(NOTE_STAGE, STAGE_REFUSED);
        return Err(-12);
    };
    // Every allocation is exclusively owned until this function returns;
    // zeroed storage is a valid value of each type (integers and arrays of
    // integers only).
    let (netlist, workspace, prepared, tables) = unsafe {
        (
            core::slice::from_raw_parts_mut(
                buffers.netlist.pointer.cast::<u8>().as_ptr(),
                NETLIST_BYTES,
            ),
            &mut *buffers.workspace.pointer.cast::<Workspace>().as_ptr(),
            &mut *buffers
                .prepared
                .pointer
                .cast::<gr_init::Prepared>()
                .as_ptr(),
            &mut *buffers.tables.pointer.cast::<memsys_zbc::Tables>().as_ptr(),
        )
    };
    let (region, golden) = match non_ctx_load(level.firmware, notes, netlist, workspace) {
        Ok(parsed) => parsed,
        Err(reason) => return refuse(notes, reason),
    };
    let vbios = match vbios_overrides(
        level.lease,
        guard,
        notes,
        &buffers.image,
        nv_rs_core::gpu::rom::GV100_MAX_BYTES,
    ) {
        Ok(vbios) => vbios,
        Err(reason) => return refuse(notes, reason),
    };
    for (index, address) in level.buffers.iter().enumerate() {
        notes.note(NOTE_BUFFER + index as u32, (address >> 12) as u32);
    }
    let mut io = GrIo {
        registers: guard,
        notes: Notes(notes.0),
        records,
        words: overrides.words,
        record: providers::FeatureRecord::default(),
        gpu_6d41: overrides.gpu_6d41,
        gpu_4de4: software.gpu_4de4 != 0,
        gpc_count: 0,
        vbios,
        default_us: software.default_us,
        deadline_ns: 0,
        dry: true,
        observed: Observed {
            first: core::array::from_fn(|_| black_box(0)),
            first_seen: 0,
            reads: 0,
            writes: 0,
            queries: 0,
            busy: 0,
            fuse_mask: None,
            rejected: None,
            stop: 0,
            polls: 0,
            first_poll_line: 0,
            pending_reads: 0,
        },
    };
    sequence(
        &mut io,
        notes,
        software,
        level.buffers,
        region,
        golden,
        disable_default_load,
        prepared,
        tables,
        level.while_loaded.as_deref_mut(),
    )
}

/// The buffer as the original's descriptor functions describe a page of
/// framebuffer memory: _nv040815rm gives target 0 for that address space
/// and _nv043734rm flag 0.
fn buffer(address: u64) -> load::Buffer {
    load::Buffer {
        address,
        target: 0,
        flag: 0,
        size: placement::DUMMY_PAGE_BYTES,
    }
}

fn provider_refusal(io: &GrIo<'_>, notes: &Notes) -> Result<(), i32> {
    if io.observed.stop != 0 {
        notes.note(NOTE_STOP, io.observed.stop);
    }
    refuse(notes, REFUSAL_PROVIDER)
}

#[allow(clippy::too_many_arguments)]
#[inline(never)]
fn sequence(
    io: &mut GrIo<'_>,
    notes: &Notes,
    software: &Software,
    pages: [u64; 2],
    region: &[u8],
    golden: gr_golden::GoldenRegions<'_>,
    disable_default_load: Option<u32>,
    prepared: &mut gr_init::Prepared,
    tables: &mut memsys_zbc::Tables,
    while_loaded: Option<&mut (dyn WhileLoaded + '_)>,
) -> Result<(), i32> {
    // OBJBUS+300 _nv018541rm (OBJBUS PreInitLocked in the original).
    let Ok(bus) = gr_init::bus_geometry(io) else {
        return provider_refusal(io, notes);
    };
    notes.note(
        NOTE_BUS,
        bus.gpc_count | bus.fuse_gpc_count << 8 | bus.tpcs_per_gpc << 16 | bus.bus_664 << 24,
    );
    io.gpc_count = bus.gpc_count;
    // A dry pass of InitLocked: its reads are made, its write is not.
    io.begin(true);
    let dry = run_init(io, &bus, prepared);
    if let Some(mask) = io.observed.fuse_mask {
        notes.note(NOTE_FUSE_GPC_MASK, mask);
    }
    if let Some(register) = io.observed.rejected {
        notes.note(NOTE_REJECTED_REGISTER, register);
        return refuse(notes, REFUSAL_REGISTER_WORD);
    }
    match dry {
        Ok(Ok(())) => {}
        Ok(Err(status)) => {
            notes.note(NOTE_INIT_STATUS, status.0);
            return refuse(notes, REFUSAL_INIT_STATUS);
        }
        Err(gr_init::Error::Unsupported(text)) => return refuse_text(notes, text),
        Err(gr_init::Error::Unavailable(_)) => return provider_refusal(io, notes),
    }
    let environment = gr_init::Environment {
        // _nv000790rm stores it before any stage (`FIRST_OPEN_GPU_911`).
        gpu_911: FIRST_OPEN_GPU_911,
        gpu_52fc: software.gpu_52fc,
        gpu_915: software.gpu_915,
        gpu_917: software.gpu_917,
        gpu_918: software.gpu_918,
        gpu_919: software.gpu_919,
        gpu_926: software.gpu_926,
        buffers: [buffer(pages[0]), buffer(pages[1])],
        // OBJMC, Lpwr and the Lpwr+11c0 object exist on a GV100: the
        // original ran the bodies of levels 1 and 3 on this board, and the
        // Lpwr constructor creates the control object when the Pmu object
        // exists (analysis/closed-driver-580/graphics.md).
        mc_present: true,
        lpwr_present: true,
        lpwr_11c0_present: true,
        non_ctx_load: region,
        refused: load::Refused {
            gpu_90e: software.gpu_90e,
            gpu_e00: software.gpu_e00,
            gpu_d2c_path: false,
            // The GPU+22e8 object (Pmgr) exists, and its _nv051499rm returns
            // at once on a GV100 (core `gr_level::pmgr_051499_acts`).
            gpu_22e8_present: gr_level::pmgr_051499_acts(true, gr_level::GV100_PMGR_2C8),
            mig_in_use: providers::mig_in_use(providers::GV100_MIG),
            // No Falcon was started in this graph.
            fecs_running: false,
            gr_15c9_clear: false,
            gr_15ca: false,
            gr_15e5: false,
            gr_18d4: false,
            multi_gpu: software.gpu_cac != 0x20,
        },
    };
    let zbc = gr_zbc::Zbc {
        disable_default_load: disable_default_load.is_some_and(|value| value != 0),
        // MemorySystem+8cb2: 1 from the GV100 initializer _nv005807rm.
        supported: true,
        // OBJRC+164 and +168 describe an error being reported; none is in
        // this graph, and the traced first open took the idle waits.
        rc_164: 0,
        rc_168: 0,
        refused: memsys_zbc::Refused {
            restore: software.gpu_90c,
            memsys_1339: false,
            memsys_8cd0: false,
            gr_1591: false,
            mig_in_use: providers::mig_in_use(providers::GV100_MIG),
        },
    };
    tables.reset();
    let idle = load::Idle {
        gr_50: false,
        gpu_915: software.gpu_915,
        gpu_917: software.gpu_917,
        gpu_918: software.gpu_918,
        gpu_919: software.gpu_919,
        gpu_926: software.gpu_926,
    };
    {
        let inputs = prepared.inputs(&gr_init::GV100, &environment);
        let refusal =
            load::refusal(&inputs).or_else(|| memsys_zbc::refusal(&zbc.config(&inputs), tables, 0));
        if let Some(text) = refusal {
            return refuse_text(notes, text);
        }
    }

    // InitLocked.
    io.begin(false);
    let init = run_init(io, &bus, prepared);
    notes.note(
        NOTE_INIT_ACCESSES,
        io.observed.reads | io.observed.writes << 16,
    );
    let geometry = &prepared.geometry;
    let mut counts = 0u32;
    let mut masks = 0u64;
    for (index, record) in geometry.records.iter().enumerate() {
        counts |= (record.gpc.tpc_count & 0xf) << (4 * index);
        masks |= u64::from(record.tpc_mask & 0xff) << (8 * index);
    }
    notes.note(NOTE_TPC_COUNTS, counts);
    notes.note(NOTE_TPC_MASKS_LOW, masks as u32);
    notes.note(NOTE_TPC_MASKS_HIGH, (masks >> 32) as u32);
    notes.note(
        NOTE_GRINFO,
        geometry.grinfo_544 << 16 | (geometry.grinfo_554 & 0xff) << 8 | geometry.grinfo_560 & 0xff,
    );
    match init {
        Ok(Ok(())) => notes.note(NOTE_INIT_STATUS, 0),
        Ok(Err(status)) => {
            // The registers changed between the two passes. Nothing is loaded.
            notes.note(NOTE_INIT_STATUS, status.0);
            notes.note(NOTE_STAGE, STAGE_FAILED);
            return Err(-5);
        }
        Err(_) => {
            notes.note(NOTE_INIT_STATUS, 0x8000_0000);
            if io.observed.stop != 0 {
                notes.note(NOTE_STOP, io.observed.stop);
            }
            notes.note(NOTE_STAGE, STAGE_FAILED);
            return Err(-5);
        }
    }

    // StateLoad.
    io.begin(false);
    let started = crate::clock::LinuxClock.monotonic_ns();
    let loaded = {
        let inputs = prepared.inputs(&gr_init::GV100, &environment);
        run_load(io, &inputs, &zbc, tables)
    };
    let elapsed = crate::clock::LinuxClock
        .monotonic_ns()
        .saturating_sub(started)
        / 1000;
    let mut complete = false;
    match &loaded {
        Ok(Some(completed)) => {
            notes.note(NOTE_LOAD_STATUS, completed.loaded.status.0);
            notes.note(
                NOTE_ZBC_STATUS,
                completed.zbc_status.map_or(0xffff_ffff, |status| status.0),
            );
            let mut features = 0u32;
            for (index, feature) in completed.loaded.outputs.features.iter().enumerate() {
                features |= (u32::from(feature.wanted)
                    | u32::from(feature.done) << 1
                    | u32::from(feature.allowed) << 2)
                    << (3 * index);
            }
            notes.note(NOTE_FEATURES, features);
            notes.note(NOTE_GRINFO_608, completed.loaded.outputs.grinfo_608);
            complete = completed.loaded.status == NvStatus::OK && completed.loaded.gr_1591;
        }
        Ok(None) => notes.note(NOTE_LOAD_STATUS, 0x8000_0000),
        Err(load::Error::Unsupported(text)) => {
            notes.note(NOTE_LOAD_STATUS, 0x8000_0000 | NvStatus::NOT_SUPPORTED.0);
            notes.note(NOTE_REFUSAL_TEXT, text_code(text));
        }
        Err(load::Error::Unavailable(status)) => {
            notes.note(NOTE_LOAD_STATUS, status_code(Err(*status)));
        }
    }
    notes.note(NOTE_LOAD_READS, io.observed.reads);
    notes.note(NOTE_LOAD_WRITES, io.observed.writes);
    notes.note(NOTE_LOAD_US, elapsed.min(u64::from(u32::MAX)) as u32);
    notes.note(
        NOTE_LOAD_WAITS,
        io.observed.polls.min(0xffff)
            | (io.observed.first_poll_line & 0xfff) << 16
            | io.observed.pending_reads.min(0xf) << 28,
    );
    notes.note(
        NOTE_ENGINE_QUERIES,
        io.observed.queries & 0xffff | io.observed.busy << 16,
    );
    if io.observed.stop != 0 {
        notes.note(NOTE_STOP, io.observed.stop);
    }
    let load_writes = io.observed.writes;
    for (index, value) in io.observed.first.iter().enumerate() {
        if io.observed.first_seen >> index & 1 != 0 {
            notes.note(NOTE_REGISTER + index as u32, *value);
        }
    }
    notes.registers(io.registers, &READBACK, NOTE_READBACK);

    // The level above, only with Graphics loaded as the original has it
    // when it starts the Falcons.
    if let (Some(above), true) = (while_loaded, complete) {
        let mut golden = golden;
        let gpcs = prepared.gpcs();
        let mut total_tpcs = 0u32;
        for (i, gpc) in gpcs.iter().take(32).enumerate() {
            golden.gpc_tpc_counts[i] = gpc.tpc_count as u8;
            total_tpcs += gpc.tpc_count;
        }
        golden.gpc_count = gpcs.len().min(32) as u8;
        golden.tpc_count = total_tpcs.min(255) as u8;
        let mut reload = GrReloadState {
            records: io.records,
            words: io.words,
            record: io.record,
            gpu_6d41: io.gpu_6d41,
            gpu_4de4: io.gpu_4de4,
            gpc_count: io.gpc_count,
            vbios: io.vbios,
            default_us: io.default_us,
            prepared,
            environment: &environment,
            zbc: &zbc,
            tables,
        };
        above.run(
            io.registers,
            &Loaded {
                prepared,
                gpc_count: io.gpc_count,
                golden,
            },
            &mut reload,
        );
    }

    // StateUnload, whatever the load returned: Graphics+1620 is set as soon
    // as the load body ran, and the body turns off what the load enabled.
    io.begin(false);
    let unloaded = run_unload(
        io,
        &gr_unload::Inputs {
            gpcs: prepared.gpcs(),
            three_d: true,
            gr_188c: gr_init::GV100.gr_188c,
            gr_1620: true,
            gpu_91d: software.gpu_91d,
            idle,
            refused: gr_unload::Refused::default(),
        },
    );
    let unload_status = match &unloaded {
        Ok(Some(unloaded)) => Ok(unloaded.status),
        Ok(None) => Err(NvStatus(0x40)),
        Err(load::Error::Unsupported(text)) => {
            notes.note(NOTE_REFUSAL_TEXT, text_code(text));
            Err(NvStatus::NOT_SUPPORTED)
        }
        Err(load::Error::Unavailable(status)) => Err(*status),
    };
    notes.note(NOTE_UNLOAD_STATUS, status_code(unload_status));
    notes.note(NOTE_UNLOAD_READS, io.observed.reads);
    notes.note(NOTE_UNLOAD_WRITES, io.observed.writes);
    if io.observed.stop != 0 {
        notes.note(NOTE_STOP, io.observed.stop);
    }
    notes.registers(io.registers, &AFTER_UNLOAD, NOTE_AFTER_UNLOAD);
    if unload_status.is_err() {
        notes.note(NOTE_ALARM, load_writes);
    }
    match (complete, unload_status) {
        (true, Ok(NvStatus::OK)) => {
            notes.note(NOTE_STAGE, STAGE_COMPLETED);
            Ok(())
        }
        (false, Ok(NvStatus::OK)) => {
            notes.note(NOTE_STAGE, STAGE_STOPPED_AFTER_WRITES);
            Err(-5)
        }
        _ => {
            notes.note(NOTE_STAGE, STAGE_FAILED);
            Err(-5)
        }
    }
}
