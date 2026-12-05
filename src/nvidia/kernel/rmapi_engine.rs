//! Hardware `rmapi::channel::Engine` provider for a live GV100 GPU.
//!
//! Connects the verified RM API channel state machine (`nv_rs_core::rmapi::channel`)
//! to real GV100 hardware registers (BAR0 FIFO/CCSR/runlist/preempt/timer/bus flush)
//! and VRAM (instance blocks, USERD clear, runlist buffers, context buffers via the
//! BAR0 PRAMIN window `0x1700` / `0x700000`, saving and restoring `0x1700`).
use crate::irq::{IrqCallbacks, NONE, WAKE_THREAD};
use crate::gm107_stock_replay;
use crate::kernel_vec::KernelVec;
use core::ffi::c_void;
use core::sync::atomic::{AtomicPtr, AtomicU64, Ordering};
use nv_rs_abi::NvStatus;
use nv_rs_core::gpu::chip_arch::ArchFamily;
use nv_rs_core::gpu::gv100_irq_service::{
    StormGuardedServicer, PMC_BIT_PGRAPH, PMC_INTR_EN_SET_0, XVE_EOI,
};
use nv_rs_core::gpu::legacy_hal::{
    self,
    chip::{ChipId, ChipProfile as LegacyChipProfile},
    fifo as legacy_fifo, mmu_v1, mmu_v2_pascal, MmioOp,
};
use nv_rs_core::gpu::rc_recovery::{
    KernelMigManager, MigComputeInstance, MigGiProfile, MigGpuInstance,
};
use nv_rs_core::gpu::registers::RegisterIo;
use nv_rs_core::gpu::thermal_power::{
    ClockPerfTable, FanPolicyState, NvTemp, PowerPolicyState, ThermalPolicyState,
    ThermalThrottleLevel, NV_THERM_TEMP1_SENSOR_TSENSE_BASE,
};
use nv_rs_core::mmu::ramin::Aperture;
use nv_rs_core::rmapi::channel::{
    ContextBuffer, Engine, GrObject, Instance, KernelIds, Phase, PromoteEntry, RamfcPolicy,
    RunlistOwner, CONTEXT_BUFFERS, RUNQUEUES,
};
use nv_rs_core::rmapi::status;
use nv_rs_core::uvm::replayable_faults::{
    CoalescedFault, FaultPageMapper, ReplayType, ReplayableFaultRing, ServiceSummary,
};

unsafe extern "C" {
    fn nv_rs_pci_read32(pci: *mut c_void, offset: u64, value: *mut u32) -> i32;
    fn nv_rs_pci_write32(pci: *mut c_void, offset: u64, value: u32) -> i32;
    fn nv_rs_pci_read32_irq(pci: *mut c_void, offset: u64, value: *mut u32) -> i32;
    fn nv_rs_pci_write32_irq(pci: *mut c_void, offset: u64, value: u32) -> i32;
    fn nv_rs_pci_bar1_bytes(pci: *mut c_void, bytes: *mut u64) -> i32;
    fn nv_rs_bringup_note(pci: *mut c_void, code: u32, value: u32);
    fn nv_rs_dmesg_line(line: *const u8);
    fn nv_rs_os_busy_us(microseconds: u32);
    fn nv_rs_os_schedule_tick();
    fn nv_rs_live_pci_irq() -> bool;
    fn nv_rs_irq_bind(irq: *mut c_void, ops: *const IrqCallbacks, context: *mut c_void) -> i32;
    fn nv_rs_irq_arm(irq: *mut c_void) -> i32;
    fn nv_rs_irq_quiesce(irq: *mut c_void) -> i32;
    fn nv_rs_uvm_alloc_fault_ring(
        gpu_id: u32,
        dma_out: *mut u64,
        cpu_out: *mut *mut c_void,
        dev_out: *mut *mut c_void,
        entries_out: *mut u32,
    ) -> i32;
    fn nv_rs_uvm_free_fault_ring(dev_ptr: *mut c_void, cpu_ptr: *mut c_void, dma_addr: u64);
    fn nv_rs_uvm_fault_poll_start();
    fn nv_rs_uvm_fault_poll_stop();
    fn nv_rs_runtime_request_gr_reset(pci: *mut c_void) -> i32;
    fn nv_rs_runtime_request_hshub_update(
        pci: *mut c_void,
        cfg0: u32,
        cfg1: u32,
        cfg2: u32,
        cfg6: u32,
    ) -> i32;
    fn nv_rs_rmapi_os_page_dma(gpu_id: u32, token: u64, page_index: u64, dma_out: *mut u64) -> u32;
    fn nv_rs_nvlink_link_log(
        gpu_a: u32,
        link_a: u32,
        gpu_b: u32,
        link_b: u32,
        state_a: u32,
        state_b: u32,
    );
    fn nv_rs_nvlink_hshub_log(
        gpu_id: u32,
        peer_id: u32,
        link_mask: u32,
        cfg0: u32,
        cfg1: u32,
        cfg2: u32,
    );
}

static GOLDEN_SCRATCH_INST: AtomicU64 = AtomicU64::new(0);

/// Returns the scratch instance block VRAM physical address and global CB layout
/// used to recreate golden GR state after an RC `NV_PMC_ENABLE` GR reset.
pub(crate) fn golden_reset_params() -> Option<(u64, nv_rs_core::gpu::gr_golden::GlobalCtxBuffers)> {
    let inst = GOLDEN_SCRATCH_INST.load(Ordering::Acquire);
    if inst == 0 {
        return None;
    }
    Some((
        inst,
        nv_rs_core::gpu::gr_golden::GlobalCtxBuffers {
            bundle_cb_va: GOLDEN_BUNDLE_CB_VA,
            bundle_cb_size: GOLDEN_BUNDLE_CB_SIZE,
            pagepool_va: GOLDEN_PAGEPOOL_VA,
            attrib_cb_va: GOLDEN_ATTRIB_CB_VA,
            attrib_cb_size: GOLDEN_ATTRIB_CB_SIZE,
        },
    ))
}

static mut FAULT_BATCH_SCRATCH: [CoalescedFault; 32] = [CoalescedFault::empty(); 32];
static mut SCRUB_PB_SCRATCH: [u32; nv_rs_core::gpu::gv100_ce_scrub::MAX_PUSH_DWORDS] =
    [0; nv_rs_core::gpu::gv100_ce_scrub::MAX_PUSH_DWORDS];

/// GM107 golden-context handoff. `boot_gm10x_ctxsw` (adapter_start) stashes the
/// decoded GM10x GR netlist here after FECS/GPCCS boot; `activate_legacy` reads it
/// to build the golden context, which needs the `LiveEngine` VRAM allocator that
/// the bringup register guard does not have. Bringup is single-threaded, so a
/// plain `static mut` is sufficient (matches `FAULT_BATCH_SCRATCH` above). Lives
/// in the kernel lib (the gpu lib `forbid`s `unsafe_code`).
pub const GM107_NETLIST_MAX: usize = 0x14000;
static mut GM107_NETLIST_BUF: [u8; GM107_NETLIST_MAX] = [0; GM107_NETLIST_MAX];
static mut GM107_NETLIST_LEN: u32 = 0;
static mut GM107_NETLIST_PRESENT: bool = false;

/// Stash the decoded GM10x GR netlist for the later golden-context build.
pub fn stash_gm107_netlist(src: &[u8]) {
    unsafe {
        let n = if src.len() > GM107_NETLIST_MAX {
            GM107_NETLIST_MAX
        } else {
            src.len()
        };
        // Volatile byte stores, not copy_from_slice: the kernel module gate forbids
        // memcpy (and the inlined copy produced a GOT relocation to it).
        let dst = core::ptr::addr_of_mut!(GM107_NETLIST_BUF).cast::<u8>();
        let mut i = 0usize;
        while i < n {
            core::ptr::write_volatile(dst.add(i), src[i]);
            i += 1;
        }
        GM107_NETLIST_LEN = n as u32;
        GM107_NETLIST_PRESENT = true;
    }
}

/// Borrow the stashed netlist (`None` if GM107 boot did not run).
pub fn gm107_netlist_ref() -> Option<&'static [u8]> {
    unsafe {
        if GM107_NETLIST_PRESENT {
            Some(&GM107_NETLIST_BUF[..GM107_NETLIST_LEN as usize])
        } else {
            None
        }
    }
}

/// The top of a legacy (GM10x) die kept from the client heap for the engine's own VRAM: the
/// window between `total - reserve` and `total - 48 MiB` that `alloc_vram` hands out (instance
/// blocks, rings, GR contexts, golden image, PMU, page tables). With page-table VRAM given back
/// (`uvm_tree_free_page`) a 4-die Inkling 2 Mini run peaks near 50 MiB of it, so 256 MiB leaves
/// ~4x headroom; it was 512 MiB (stock 580.196 keeps 71 MiB).
pub(crate) fn legacy_engine_reserve(total: u64) -> u64 {
    (total / 8).min(256 * 1024 * 1024)
}

/// A block of the engine's VRAM window that was handed back: free when `root` is 0, held
/// while a bound channel may still walk page directory `root`; `bytes == 0` is an empty slot.
#[derive(Clone, Copy)]
pub struct VramHole {
    addr: u64,
    bytes: u64,
    root: u64,
}

/// hwtest 29: GM107 PMU image handoff. adapter_start decodes descriptor 0x114f638
/// (bundle 0x11437b8 tag 0x23, 0x1d700 B, the "GM20x PMU LS" image stock boots
/// non-secure on GM107) from gm20x.fw after the FECS ctxsw boot; `run_gm107_golden`
/// uploads it to VRAM and boots the PMU before the golden replay, because FECS's
/// 0xdbf ring handshake (write 0x122230, poll 0x122234) is serviced by the PMU.
pub const GM107_PMU_IMAGE_MAX: usize = 0x1_d700;
static mut GM107_PMU_IMAGE_BUF: [u8; GM107_PMU_IMAGE_MAX] = [0; GM107_PMU_IMAGE_MAX];
static mut GM107_PMU_IMAGE_LEN: u32 = 0;
static mut GM107_PMU_IMAGE_PRESENT: bool = false;

/// hwtest 29f: the GM107 PMU "super surface" (VA 0x801e000, 0x9c000 B) as the stock
/// driver left it (claude hwsurf surf1: walked the stock PMU's MMU v1 tree through
/// PRAMIN). Sparse `(byte offset, word)`; every other word is zero. Left out: the
/// self-pointer at +0x10600/+0x10604 (written at boot with our VRAM address), two
/// never-written VRAM noise ranges (+0x79500, +0x7a700) and the board serial digits in
/// the InfoROM OBD copy at +0x7c000. Holds the board-object groups (perf, volt, therm,
/// fan) the PMU acts on; hwtest 29e booted it on zeros and the die fell off the bus.
pub const GM107_PMU_SURFACE_BYTES: u64 = 0x9_c000;
pub static GM107_PMU_SURFACE_WORDS: [(u32, u32); 284] = [
    (0x10610, 0xa7c66ad2), (0x10614, 0x8d330836), (0x10618, 0xebcc394a), (0x1061c, 0xc803a222),
    (0x10620, 0x9a44c8b2), (0x10624, 0x00000001), (0x10628, 0x0000023b), (0x1062c, 0xa5a5a5a5),
    (0x10630, 0xa5a5a5a5), (0x10634, 0xa5a5a5a5), (0x10638, 0xa5a50000), (0x1063c, 0xa5a5a500),
    (0x10640, 0x00000001), (0x132b0, 0x0027ff01), (0x132b4, 0x00000001), (0x132b8, 0x00000001),
    (0x132d0, 0x0000004e), (0x132d4, 0x00001000), (0x132e0, 0x0000000a), (0x132e4, 0x0000000a),
    (0x132e8, 0x76070005), (0x132f4, 0x00001000), (0x1b0d0, 0x0026ff01), (0x1b0d4, 0x00000001),
    (0x1b0d8, 0x00000001), (0x1b0dc, 0x00000a5a), (0x1b0e0, 0x00000001), (0x1b0e4, 0x10000000),
    (0x1b0e8, 0x00001000), (0x1b0ec, 0x000003ad), (0x1b0f0, 0x0000434f), (0x1b0f4, 0x00001070),
    (0x1b0f8, 0xffffab00), (0x1b6e0, 0x002aff01), (0x1b6e4, 0x00020002), (0x1b6e8, 0x00000003),
    (0x1b6f0, 0x0000004e), (0x1b6f4, 0x00800000), (0x1b6f8, 0x00000a28), (0x1b6fc, 0x00000002),
    (0x1b700, 0x00000002), (0x1b704, 0x00980100), (0x1b708, 0x00000a28), (0x1b70c, 0x00000002),
    (0x1bcf0, 0x0029ff01), (0x1bcf4, 0x00000003), (0x1bcf8, 0x00000007), (0x1bcfc, 0x00010120),
    (0x1bd00, 0xff02ff00), (0x1bd04, 0xffffffff), (0x1bd08, 0xffffffff), (0x1bd0c, 0xffffffff),
    (0x1bd10, 0xffffffff), (0x1bd18, 0x00000003), (0x1bd1c, 0x00000003), (0x1bd24, 0x00000004),
    (0x1bd3c, 0x000000ff), (0x1bd48, 0x00001000), (0x1bd78, 0x000000ff), (0x1bd90, 0x00000001),
    (0x1bd94, 0x00000203), (0x1bd98, 0x000007d0), (0x1bd9c, 0x0000fa00), (0x1bda0, 0x0000fa00),
    (0x1bda4, 0xffffffff), (0x1bda8, 0xffffffff), (0x1bdac, 0x00000100), (0x1bdb0, 0x0000fa00),
    (0x1bdb4, 0x0000fa00), (0x1bdb8, 0x000000fe), (0x1bdbc, 0x0000fa00), (0x1bdf8, 0x00000100),
    (0x1bdfc, 0xffffffff), (0x1be04, 0x000000fe), (0x1be08, 0xffffffff), (0x1be64, 0x10000800),
    (0x1be68, 0x00000003), (0x1bf70, 0x00000002), (0x1bf74, 0x00000101), (0x1bf78, 0x000003e8),
    (0x1bf7c, 0x00007530), (0x1bf80, 0x00007530), (0x1bf84, 0xffffffff), (0x1bf88, 0xffffffff),
    (0x1bf8c, 0x00000100), (0x1bf90, 0x00007530), (0x1bf94, 0x00007530), (0x1bf98, 0x000000fe),
    (0x1bf9c, 0x00007530), (0x1bfd8, 0x00000100), (0x1bfdc, 0xffffffff), (0x1bfe4, 0x000000fe),
    (0x1bfe8, 0xffffffff), (0x1c044, 0x00000ccd), (0x1c154, 0x00000102), (0x1c158, 0x00006784),
    (0x1c15c, 0x0000cf08), (0x1c160, 0x0000cf08), (0x1c164, 0xffffffff), (0x1c168, 0xffffffff),
    (0x1c16c, 0x00000100), (0x1c170, 0x0000cf08), (0x1c174, 0x0000cf08), (0x1c178, 0x000000fe),
    (0x1c17c, 0x0000cf08), (0x1c1b8, 0x00000100), (0x1c1bc, 0xffffffff), (0x1c1c4, 0x000000fe),
    (0x1c1c8, 0xffffffff), (0x1c240, 0x00000100), (0x1c244, 0x00001770), (0x1c260, 0xffffffff),
    (0x1f990, 0x00ffff01), (0x1f994, 0x00000002), (0x1f998, 0x00000003), (0x1f9a8, 0x00000ccd),
    (0x1f9d4, 0x00000001), (0x1f9d8, 0x00001000), (0x1ffa0, 0x00ffff01), (0x203b0, 0x0028ff01),
    (0x203b4, 0x00000004), (0x203b8, 0x0000000f), (0x203bc, 0x001e0100), (0x203c0, 0x000003e8),
    (0x203c4, 0x00000004), (0x203c8, 0x00000003), (0x203cc, 0x0000000f), (0x203e0, 0x00000003),
    (0x203e4, 0x000000f6), (0x203e8, 0x00b71b00), (0x203ec, 0x0000104a), (0x203f0, 0xfffffe34),
    (0x203f8, 0x00001000), (0x20530, 0x00000003), (0x20534, 0x000000f9), (0x20538, 0x00b71b00),
    (0x2053c, 0x0000104e), (0x20540, 0xfffffe34), (0x20548, 0x00001000), (0x20560, 0x00000100),
    (0x20680, 0x00000001), (0x20684, 0x000000f5), (0x20688, 0x00b71b00), (0x2068c, 0x00001000),
    (0x20690, 0x00001770), (0x20698, 0x00001000), (0x206a0, 0x00000003), (0x206b0, 0x00000100),
    (0x207d0, 0x00000001), (0x207d4, 0x00000001), (0x207d8, 0x00100590), (0x207dc, 0x00001000),
    (0x207e8, 0x00001000), (0x207f0, 0x00000001), (0x20800, 0x00000202), (0x22de0, 0x00ffff01),
    (0x22de4, 0x00000003), (0x22de8, 0x00000007), (0x22df8, 0x00001000), (0x22e34, 0x00000001),
    (0x22e38, 0x00001000), (0x22e78, 0x00000ccd), (0x394b0, 0x00230102), (0x394b4, 0x00000002),
    (0x394b8, 0x00000003), (0x394e0, 0x00000001), (0x394e4, 0x01000001), (0x394e8, 0x00010000),
    (0x394ec, 0xffff0000), (0x394f0, 0x0000fff8), (0x39510, 0x00000001), (0x39514, 0x01000001),
    (0x39518, 0x00010900), (0x3951c, 0xffff0900), (0x39520, 0x000108f8), (0x3952c, 0x00000001),
    (0x3c4b0, 0x00220101), (0x3c4b4, 0x00000001), (0x3c4b8, 0x00000001), (0x3c4c0, 0x00000001),
    (0x3c4c4, 0x00010000), (0x3c4c8, 0x00040000), (0x3c4cc, 0xffff0000), (0x3c4d0, 0x75f1ffff),
    (0x3c4d4, 0x02a80001), (0x7c000, 0x44424f01), (0x7c004, 0x00800101), (0x7c008, 0x18121900),
    (0x7c00c, 0x53455420), (0x7c010, 0x4d20414c), (0x7c014, 0x00003031), (0x7c034, 0x36314800),
    (0x7c038, 0x33302d31), (0x7c03c, 0x312d3330), (0x7c040, 0x00003030), (0x7c050, 0x2d303039),
    (0x7c054, 0x30343232), (0x7c058, 0x31302d35), (0x7c05c, 0x302d3030), (0x7c060, 0x00003033),
    (0x7c064, 0x50313041), (0x7c068, 0x2d393936), (0x7c06c, 0x30343232), (0x7c070, 0x30302d35),
    (0x7c074, 0x312d3037), (0x7c078, 0x00003032), (0x7c0e4, 0x0000004f), (0x7c0e8, 0x00000042),
    (0x7c0ec, 0x00000044), (0x7c0f0, 0x00000001), (0x7c0f4, 0x00000001), (0x7c0f8, 0x00000080),
    (0x7c100, 0x20181219), (0x7c104, 0x00000054), (0x7c108, 0x00000045), (0x7c10c, 0x00000053),
    (0x7c110, 0x0000004c), (0x7c114, 0x00000041), (0x7c118, 0x00000020), (0x7c11c, 0x0000004d),
    (0x7c120, 0x00000031), (0x7c124, 0x00000030), (0x7c1a4, 0x00000048), (0x7c1a8, 0x00000031),
    (0x7c1ac, 0x00000036), (0x7c1b0, 0x00000031), (0x7c1b4, 0x0000002d), (0x7c1b8, 0x00000030),
    (0x7c1bc, 0x00000033), (0x7c1c0, 0x00000030), (0x7c1c4, 0x00000033), (0x7c1c8, 0x0000002d),
    (0x7c1cc, 0x00000031), (0x7c1d0, 0x00000030), (0x7c1d4, 0x00000030), (0x7c210, 0x00000039),
    (0x7c214, 0x00000030), (0x7c218, 0x00000030), (0x7c21c, 0x0000002d), (0x7c220, 0x00000032),
    (0x7c224, 0x00000032), (0x7c228, 0x00000034), (0x7c22c, 0x00000030), (0x7c230, 0x00000035),
    (0x7c234, 0x0000002d), (0x7c238, 0x00000030), (0x7c23c, 0x00000031), (0x7c240, 0x00000030),
    (0x7c244, 0x00000030), (0x7c248, 0x0000002d), (0x7c24c, 0x00000030), (0x7c250, 0x00000033),
    (0x7c254, 0x00000030), (0x7c260, 0x00000041), (0x7c264, 0x00000030), (0x7c268, 0x00000031),
    (0x7c26c, 0x00000050), (0x7c270, 0x00000036), (0x7c274, 0x00000039), (0x7c278, 0x00000039),
    (0x7c27c, 0x0000002d), (0x7c280, 0x00000032), (0x7c284, 0x00000032), (0x7c288, 0x00000034),
    (0x7c28c, 0x00000030), (0x7c290, 0x00000035), (0x7c294, 0x0000002d), (0x7c298, 0x00000030),
    (0x7c29c, 0x00000030), (0x7c2a0, 0x00000037), (0x7c2a4, 0x00000030), (0x7c2a8, 0x0000002d),
    (0x7c2ac, 0x00000031), (0x7c2b0, 0x00000032), (0x7c2b4, 0x00000030), (0x7c430, 0x4d454f01),
    (0x7c434, 0x02000001), (0x7c634, 0x0000004f), (0x7c638, 0x00000045), (0x7c63c, 0x0000004d),
    (0x7c640, 0x00000001), (0x7c648, 0x00000200), (0x98518, 0x00000001), (0x9b59c, 0x00000001),
];

/// hwtest 29h: the first 11 stock RM->PMU commands (handoff/stock-pmu-conv.txt #1-#11):
/// unit 0x18 setup (#1-#6), unit 0x06/0x03 control (#7-#11). No clock (0x11/0x14) or
/// memory-clock script (0x02) commands. Each: (queue, entry[3], payload DMEM addr, payload).
pub static GM107_PMU_CMDS: [(u32, [u32; 3], u32, &[u32]); 11] = [
    (1, [0x01010c18, 0x0, 0x5800], 0x5800, &[0x91800, 0x1b, 0x0, 0x0, 0x410102, 0x0, 0x62e08, 0xc3500, 0x0, 0x41eb0, 0xc5c10, 0x0, 0x0, 0x27ac40, 0xd8acc, 0x0, 0x41eb0, 0x24aea0, 0x0, 0x3801, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0xc5c10, 0x1, 0xbd358, 0x83d60, 0x1, 0xbd358, 0x99520, 0x6590, 0xbd358, 0x9e340, 0x0, 0xbd358, 0xbf680, 0x6590, 0xbd358, 0xc5c10, 0x0, 0xbd358, 0x10c110, 0x0, 0xc96a8, 0x1126a0, 0x0, 0xcaf12, 0x118c30, 0x0, 0xcc77c, 0x11f1c0, 0x0, 0xcdfe6, 0x125750, 0x0, 0xcdfe6, 0x12c0c8, 0x0, 0xcf850, 0x132658, 0x0, 0xd10ba, 0x138be8, 0x0, 0xd2924, 0x13f178, 0x0, 0xd2924, 0x145708, 0x0, 0xd418e, 0x14bc98, 0x0, 0xd59f8, 0x152228, 0x0, 0xd7262, 0x1587b8, 0x0, 0xd7262, 0x15f130, 0x0, 0xd7262, 0x1656c0, 0x0, 0xd8acc, 0x16bc50, 0x0, 0xda336, 0x1721e0, 0x0, 0xdbba0, 0x178770, 0x0, 0xdd40a, 0x17ed00, 0x0, 0xdec74, 0x185290, 0x0, 0xe04de, 0x18bc08, 0x0, 0xe1d48, 0x192198, 0x0, 0xe35b2, 0x198728, 0x0, 0xe4e1c, 0x19ecb8, 0x0, 0xe6686, 0x1a5248, 0x0, 0xe7ef0, 0x1ab7d8, 0x0, 0xe975a, 0x1b1d68, 0x0, 0xeafc4, 0x1b82f8, 0x0, 0xec82e, 0x1bec70, 0x0, 0xee098, 0x1c5200, 0x0, 0xef902, 0x1cb790, 0x0, 0xf116c, 0x1d1d20, 0x0, 0xf29d6, 0x1d82b0, 0x0, 0xf5aaa, 0x1de840, 0x0, 0xf5aaa, 0x1e4dd0, 0x0, 0xf7314, 0x1eb360, 0x0, 0xf8b7e, 0x1f1cd8, 0x0, 0xfbc52, 0x1f8268, 0x0, 0xfd4bc, 0x1fe7f8, 0x0, 0x100590, 0x204d88, 0x0, 0x101dfa, 0x20b318, 0x0, 0x104ece, 0x2118a8, 0x0, 0x106738, 0x217e38, 0x0, 0x10980c, 0x21e3c8, 0x0, 0x10b076, 0x224d40, 0x0, 0x10e14a, 0x22b2d0, 0x0, 0x112a88, 0x231860, 0x0, 0x1173c6, 0x237df0, 0x0, 0x11edd8, 0x23e380, 0x0, 0x124f80, 0x244910, 0x0, 0x124f80, 0x24aea0, 0x0, 0x124f80, 0x251818, 0x0, 0x124f80, 0x257da8, 0x0, 0x124f80, 0x25e338, 0x0, 0x124f80, 0x2648c8, 0x0, 0x124f80, 0x26ae58, 0x0, 0x124f80, 0x2713e8, 0x0, 0x124f80, 0x277978, 0x0, 0x124f80, 0x27df08, 0x0, 0x124f80, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x1000000, 0xff00ffff, 0xffffffff, 0x2000000, 0x1, 0x1f8268, 0x1, 0x24aea0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0]),
    (1, [0x02010c18, 0x0, 0x5800], 0x5800, &[0x1800, 0x1b, 0x0, 0x0, 0x2a]),
    (1, [0x03010c18, 0x0, 0x5800], 0x5800, &[0x1800, 0x1b, 0x0, 0x0, 0x26]),
    (1, [0x04010c18, 0x0, 0x5800], 0x5800, &[0x1800, 0x1b, 0x0, 0x0, 0x27]),
    (1, [0x05010c18, 0x0, 0x5800], 0x5800, &[0x1800, 0x1b, 0x0, 0x0, 0x28]),
    (1, [0x06010c18, 0x0, 0x5800], 0x5800, &[0x1800, 0x1b, 0x0, 0x0, 0x29]),
    (0, [0x07010c06, 0x200, 0x5800], 0x5800, &[0x602, 0x1b, 0x0, 0x0, 0x0, 0x10, 0x0, 0x0, 0x1f9, 0x3e8]),
    (0, [0x08010c06, 0x0, 0x5840], 0x5840, &[0x130600, 0x1b, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x2a4133, 0x4]),
    (0, [0x09010c03, 0x0, 0x5800], 0x5800, &[0x90300, 0x1b, 0x0, 0x0, 0x2a0133, 0x4]),
    (0, [0x0a010c06, 0x200, 0x5800], 0x5800, &[0x10602, 0x1b, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0]),
    (0, [0x0b010c06, 0x0, 0x5840], 0x5840, &[0x200600, 0x1b, 0x0, 0x0, 0x0, 0x0, 0x0]),
];

/// Stash the decoded GM107 PMU image for the later PMU boot.
pub fn stash_gm107_pmu_image(src: &[u8]) {
    unsafe {
        let n = if src.len() > GM107_PMU_IMAGE_MAX {
            GM107_PMU_IMAGE_MAX
        } else {
            src.len()
        };
        // Volatile byte stores, not copy_from_slice: the kernel module gate forbids
        // memcpy (same reason as `stash_gm107_netlist` above).
        let dst = core::ptr::addr_of_mut!(GM107_PMU_IMAGE_BUF).cast::<u8>();
        let mut i = 0usize;
        while i < n {
            core::ptr::write_volatile(dst.add(i), src[i]);
            i += 1;
        }
        GM107_PMU_IMAGE_LEN = n as u32;
        GM107_PMU_IMAGE_PRESENT = true;
    }
}

/// Borrow the stashed PMU image (`None` if the unpack did not run).
pub fn gm107_pmu_image_ref() -> Option<&'static [u8]> {
    unsafe {
        if GM107_PMU_IMAGE_PRESENT {
            Some(&GM107_PMU_IMAGE_BUF[..GM107_PMU_IMAGE_LEN as usize])
        } else {
            None
        }
    }
}

/// Stock RM->PMU command #27 (stock-pmu-conv.txt, mmio-mmio2.txt l.310304): the unit 0x02
/// register script stock posts to switch the memory clock to P0 (456 words at DMEM 0x5800).
pub static GM107_MCLK_P0_SCRIPT: [u32; 456] = [
    0x10201, 0x1b, 0x0, 0x0, 0x0, 0x0, 0x20034, 0xa,
    0x30020, 0x1, 0x0, 0x70021, 0x10f330, 0x100024, 0xd638, 0x6000,
    0xd604, 0x1, 0x2002e, 0x4e20, 0x90021, 0x10f200, 0x2cf9000, 0x10f910,
    0x80c0000, 0x10f914, 0x80c0000, 0x10f210, 0x0, 0x2002e, 0x3e8, 0x30021,
    0x10f310, 0x1, 0x2002e, 0x3e8, 0xd0021, 0x10f348, 0x700188, 0x10f200,
    0x82cf9000, 0x10f314, 0x1, 0x10f200, 0x2cf9000, 0x10f090, 0x61, 0x10f090,
    0xc000007f, 0x2002e, 0x3e8, 0x230021, 0x10f698, 0x0, 0x10f69c, 0x0,
    0x10fd40, 0x20, 0x10f824, 0x808bff84, 0x10f800, 0x0, 0x1373f0, 0x3,
    0x10f830, 0x679010, 0x1373f4, 0x10111, 0x1373f4, 0x10110, 0x1373f4, 0x10100,
    0x132020, 0x20030000, 0x137320, 0x0, 0x132030, 0x5551009, 0x132034, 0xfe150555,
    0x132024, 0xa3801, 0x132028, 0xf0080000, 0x132020, 0x20030001, 0x20000, 0x20000,
    0x20001, 0x137390, 0x30015, 0x20000, 0xfa00, 0xb0021, 0x132028, 0xf0000000,
    0x1373f4, 0x100, 0x132000, 0x98010000, 0x132004, 0x11101, 0x132000, 0x98010001,
    0x20000, 0x2, 0x20001, 0x137390, 0x30015, 0x2, 0xfa00, 0x3b0021,
    0x1373f4, 0x1100, 0x1373f4, 0x1110, 0x1373ec, 0x30000, 0x1373f0, 0x2,
    0x1373f4, 0x1112, 0x1373f4, 0x12, 0x10f808, 0x7aa80050, 0x10f200, 0x2cf1000,
    0x10f65c, 0x22, 0x10f60c, 0xfd0000d0, 0x10f824, 0xf788ff84, 0x10f82c, 0x50000,
    0x10f830, 0x67a010, 0x10f248, 0xd0c44d4, 0x10f290, 0x154e9139, 0x10f294, 0x24f54291,
    0x10f298, 0x8c140900, 0x10f29c, 0x230035ef, 0x10f2a0, 0x43630033, 0x10f2a4, 0xa6f270b2,
    0x10f2a8, 0x200860f, 0x10f2cc, 0xd073400, 0x10f2e8, 0x7, 0x10f604, 0x70000001,
    0x10f870, 0x0, 0x100770, 0x4, 0x10f250, 0xd2, 0x10f24c, 0x110435ae,
    0x10f090, 0x4000007e, 0x2002e, 0x7d0, 0xd0021, 0x10f314, 0x1, 0x10f310,
    0x1, 0x10f210, 0x80000000, 0x10f294, 0x24f54291, 0x10f910, 0xa4010000, 0x10f914,
    0xa4010000, 0x20000, 0x0, 0x20001, 0x110974, 0x30015, 0xf, 0x7a120,
    0x20001, 0x111974, 0x30015, 0xf, 0x7a120, 0x2002e, 0x3e8, 0x90021,
    0x10f294, 0x24f54291, 0x10f338, 0x300200, 0x10f300, 0x65, 0x10f354, 0x800002,
    0x2002e, 0x3e8, 0xb0021, 0x10f344, 0x600ee8, 0x10f348, 0x700100, 0x10f200,
    0x82cf1000, 0x10f318, 0x1, 0x10f200, 0x2cf1000, 0x2002e, 0x3e8, 0x70021,
    0x10f978, 0x887e1e4f, 0x10f910, 0xa40e0000, 0x10f914, 0xa40e0000, 0x20000, 0x0,
    0x20001, 0x110974, 0x30015, 0xf, 0x7a120, 0x20001, 0x111974, 0x30015,
    0xf, 0x7a120, 0x2002e, 0x3e8, 0x70021, 0x10f800, 0x4, 0x10f910,
    0x250c0000, 0x10f914, 0x250c0000, 0x30020, 0x0, 0x0, 0x20034, 0xb,
    0x30021, 0x10f200, 0x2cf1800, 0x20016, 0x0, 0x0, 0x0, 0x0,
    0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0,
    0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0,
    0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0,
    0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0,
    0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0,
    0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0,
    0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0,
    0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0,
    0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0,
    0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0,
    0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0,
    0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0,
    0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0,
    0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0,
    0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0,
    0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0,
    0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0,
    0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0,
    0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0,
    0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0,
    0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0,
    0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0,
    0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0,
    0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x3fc, 0x30,
];

/// Per-GPU `(pci, irq_handle, generation)` table so multi-GPU systems never overwrite or steal
/// another GPU's cold IRQ registration across probes, reactivations, or Xid recovery re-arms.
static COLD_IRQ_PCI: [AtomicPtr<c_void>; MAX_LIVE_GPUS] =
    [const { AtomicPtr::new(core::ptr::null_mut()) }; MAX_LIVE_GPUS];
static COLD_IRQ_HANDLE: [AtomicPtr<c_void>; MAX_LIVE_GPUS] =
    [const { AtomicPtr::new(core::ptr::null_mut()) }; MAX_LIVE_GPUS];
static COLD_IRQ_GEN: [AtomicU64; MAX_LIVE_GPUS] = [const { AtomicU64::new(0) }; MAX_LIVE_GPUS];
static NEXT_COLD_IRQ_GEN: AtomicU64 = AtomicU64::new(1);

pub(crate) fn set_cold_irq_handle(pci: *mut c_void, handle: *mut c_void) {
    if pci.is_null() {
        return;
    }
    let next_gen = if handle.is_null() {
        0
    } else {
        NEXT_COLD_IRQ_GEN.fetch_add(1, Ordering::AcqRel)
    };
    for i in 0..MAX_LIVE_GPUS {
        if COLD_IRQ_PCI[i].load(Ordering::Acquire) == pci {
            COLD_IRQ_GEN[i].store(next_gen, Ordering::Release);
            COLD_IRQ_HANDLE[i].store(handle, Ordering::Release);
            if handle.is_null() {
                COLD_IRQ_PCI[i].store(core::ptr::null_mut(), Ordering::Release);
            }
            return;
        }
    }
    if handle.is_null() {
        return;
    }
    for i in 0..MAX_LIVE_GPUS {
        if COLD_IRQ_PCI[i]
            .compare_exchange(
                core::ptr::null_mut(),
                pci,
                Ordering::AcqRel,
                Ordering::Acquire,
            )
            .is_ok()
        {
            COLD_IRQ_GEN[i].store(next_gen, Ordering::Release);
            COLD_IRQ_HANDLE[i].store(handle, Ordering::Release);
            return;
        }
    }
}

fn lookup_cold_irq_handle(pci: *mut c_void) -> (*mut c_void, u64) {
    if pci.is_null() {
        return (core::ptr::null_mut(), 0);
    }
    for i in 0..MAX_LIVE_GPUS {
        if COLD_IRQ_PCI[i].load(Ordering::Acquire) == pci {
            let handle = COLD_IRQ_HANDLE[i].load(Ordering::Acquire);
            let r#gen = COLD_IRQ_GEN[i].load(Ordering::Acquire);
            return (handle, r#gen);
        }
    }
    (core::ptr::null_mut(), 0)
}

/// Lockless BAR0 register accessor safe in hard-IRQ context (`nv_rs_pci_read32_irq` /
/// `nv_rs_pci_write32_irq` never acquire the sleeping `p->access` mutex).
struct IrqTopIo(*mut c_void);

impl RegisterIo for IrqTopIo {
    fn read32(&mut self, offset: u32) -> Result<u32, NvStatus> {
        let mut val = 0u32;
        if !self.0.is_null() {
            unsafe {
                let _ = nv_rs_pci_read32_irq(self.0, u64::from(offset), &mut val);
            }
        }
        Ok(val)
    }

    fn write32(&mut self, offset: u32, value: u32) -> Result<(), NvStatus> {
        if !self.0.is_null() {
            unsafe {
                let _ = nv_rs_pci_write32_irq(self.0, u64::from(offset), value);
            }
        }
        Ok(())
    }
}

unsafe extern "C" fn live_irq_mask(ctx: *mut c_void) -> i32 {
    unsafe {
        if ctx.is_null() {
            return -22;
        }
        let eng = &mut *ctx.cast::<LiveEngine>();
        eng.irq_armed = false;
        if !eng.pci.is_null() {
            let mut irq_io = IrqTopIo(eng.pci);
            let _ = StormGuardedServicer::mask_all(&mut irq_io);
        }
        0
    }
}

unsafe extern "C" fn live_irq_unmask(ctx: *mut c_void) -> i32 {
    unsafe {
        if ctx.is_null() {
            return -22;
        }
        let eng = &mut *ctx.cast::<LiveEngine>();
        if eng.pci.is_null()
            || eng.irq_servicer.active_mask == 0
            || eng.irq_servicer.stuck_mask != 0
        {
            return -5;
        }
        let mut irq_io = IrqTopIo(eng.pci);
        let _ = irq_io.write32(XVE_EOI, 0);
        let _ = irq_io.write32(PMC_INTR_EN_SET_0, eng.irq_servicer.active_mask);
        eng.irq_armed = true;
        0
    }
}

unsafe extern "C" fn live_irq_top(ctx: *mut c_void, _vector: u32) -> u32 {
    unsafe {
        if ctx.is_null() {
            return NONE;
        }
        let eng = &mut *ctx.cast::<LiveEngine>();
        if eng.irq_top_half() {
            WAKE_THREAD
        } else {
            NONE
        }
    }
}

unsafe extern "C" fn live_irq_thread(ctx: *mut c_void, _vector: u32) {
    unsafe {
        if ctx.is_null() {
            return;
        }
        let eng = &mut *ctx.cast::<LiveEngine>();
        eng.irq_thread_service();
    }
}

static LIVE_IRQ_OPS: IrqCallbacks = IrqCallbacks {
    mask: live_irq_mask,
    unmask: live_irq_unmask,
    top: live_irq_top,
    thread: live_irq_thread,
};

const NOTE_GOLDEN: u32 = 0x474f_0001;
const NOTE_GOLDEN_STEP: u32 = 0x474f_0002;
const NOTE_GOLDEN_MB0: u32 = 0x474f_0003;
const NOTE_GOLDEN_STAT: u32 = 0x474f_0004;
const NOTE_IRQ_SERVICED: u32 = 0x4952_0001;
const NOTE_IRQ_STORM: u32 = 0x4952_0002;
const NOTE_SCRUB_CE: u32 = 0x5343_0001;
const NOTE_BAR1_EXTEND: u32 = 0x4231_0020;

// GM107 golden-context bringup diagnostics (die 06:00.0 hardware test): which
// golden step failed, the FECS mailbox/result after bind and save, the GPC/TPC
// counts read from hardware, and the instance-block / PDB addresses.
const NOTE_GM107_PREP: u32 = 0x4747_0001; // 1=no netlist, 2=parse fail
const NOTE_GM107_GPC: u32 = 0x4747_0002; // GPC count read
const NOTE_GM107_TPC: u32 = 0x4747_0003; // total TPC count read
const NOTE_GM107_INST: u32 = 0x4747_0004; // instance block phys (low 32)
const NOTE_GM107_PDE: u32 = 0x4747_0005; // PDB word written at inst+0x200
const NOTE_GM107_IDLE: u32 = 0x4747_0006; // wait_gr_idle NvStatus
const NOTE_GM107_RESET: u32 = 0x4747_0007; // ctxsw_reset NvStatus
const NOTE_GM107_BIND: u32 = 0x4747_0008; // fecs_bind NvStatus
const NOTE_GM107_BIND_MB0: u32 = 0x4747_0009; // 0x409800 after bind
const NOTE_GM107_BIND_RES: u32 = 0x4747_000a; // 0x409804 after bind
const NOTE_GM107_REPLAY: u32 = 0x4747_000b; // replay_init_lists_gm107 NvStatus
const NOTE_GM107_SAVE: u32 = 0x4747_000c; // fecs_golden_save NvStatus
const NOTE_GM107_SAVE_MB0: u32 = 0x4747_000d; // 0x409800 after save
const NOTE_GM107_SAVE_RES: u32 = 0x4747_000e; // 0x409804 after save
// FECS halt state around the bind (CPUCTL 0x409100, GPCCS 0x41a100, GR_CUR_CTX
// 0x409b00/0x409b04). The 0x160 replayable-fault register is Volta-only; dropped.
const NOTE_GM107_CPUCTL_IDLE: u32 = 0x4747_000f; // CPUCTL after wait_gr_idle
const NOTE_GM107_CPUCTL_PRE: u32 = 0x4747_0010; // CPUCTL entering bind (after reset)
const NOTE_GM107_GPCCS_PRE: u32 = 0x4747_0011; // GPCCS entering bind
const NOTE_GM107_CURCTX_PRE: u32 = 0x4747_0012; // GR_CUR_CTX entering bind
const NOTE_GM107_CURCTX_HI_PRE: u32 = 0x4747_0013; // 0x409b04 entering bind
const NOTE_GM107_CPUCTL_POST: u32 = 0x4747_0015; // CPUCTL leaving bind
const NOTE_GM107_GPCCS_POST: u32 = 0x4747_0016; // GPCCS leaving bind
const NOTE_GM107_CURCTX_POST: u32 = 0x4747_0017; // GR_CUR_CTX leaving bind
const NOTE_GM107_CURCTX_HI_POST: u32 = 0x4747_0018; // 0x409b04 leaving bind
// Readback of what FECS reads: instance-block words inst+0x200..0x214 and the PDE/PTE
// for GOLDEN_CTX_VA, walked with the hardware big-page shift (0x100c80 bit 0: 0 = 128K
// -> PDE index 0x20, 1 = 64K -> 0x40 for this VA). The old hardcoded 64K walk filled
// 0x40 while the die reads 0x20, so FECS fetched an empty PDE and faulted (hwtest 4).
const NOTE_GM107_RB_200: u32 = 0x4747_001a; // inst+0x200 (PDB word)
const NOTE_GM107_RB_204: u32 = 0x4747_001b; // inst+0x204 (PDB hi)
const NOTE_GM107_RB_208: u32 = 0x4747_001c; // inst+0x208 (VA limit lo)
const NOTE_GM107_RB_20c: u32 = 0x4747_001d; // inst+0x20c (VA limit hi)
const NOTE_GM107_RB_210: u32 = 0x4747_001e; // inst+0x210 (WFI/GR-ctx lo)
const NOTE_GM107_RB_214: u32 = 0x4747_001f; // inst+0x214 (WFI/GR-ctx hi)
const NOTE_GM107_PDE_LO: u32 = 0x4747_0020; // PDE for GOLDEN_CTX_VA (lo)
const NOTE_GM107_PDE_HI: u32 = 0x4747_0021; // PDE for GOLDEN_CTX_VA (hi)
const NOTE_GM107_PTE_LO: u32 = 0x4747_0022; // PTE for GOLDEN_CTX_VA (lo)
const NOTE_GM107_PTE_HI: u32 = 0x4747_0023; // PTE for GOLDEN_CTX_VA (hi)
// Maxwell MMU fault dump after a bind timeout (nouveau gk104_fifo_fault): PFIFO
// intr 0x2100 (bit 28 = MMU fault), faulting-unit mask 0x259c, MMU control 0x100c80
// (big-page size), and per faulting unit 0x2800+unit*0x10 (+0 inst, +4 VA lo, +8 VA
// hi, +0xc info).
const NOTE_GM107_FAULT_INTR: u32 = 0x4747_0024; // 0x2100
const NOTE_GM107_FAULT_UNITS: u32 = 0x4747_0025; // 0x259c
const NOTE_GM107_FAULT_MMUCTL: u32 = 0x4747_0026; // 0x100c80
const NOTE_GM107_FAULT_UNIT_BASE: u32 = 0x4747_0030; // + unit*4 + field (unit 0..15)
// Golden scratch-context unload (`_nv033702rm`, GV100 create_golden steps 6-7). hwtest 5:
// the GM107 path stopped after the save, FECS kept the scratch context current
// (`0x409b00 = 0x800fcb9f`) and the host's first real context switch never happened.
const NOTE_GM107_UNLOAD: u32 = 0x4747_0027; // fecs_unload_ctx NvStatus
const NOTE_GM107_UNLOAD_MB0: u32 = 0x4747_0028; // 0x409800 after unload
const NOTE_GM107_UNLOAD_CURCTX: u32 = 0x4747_0029; // GR_CUR_CTX 0x409b00 after unload
const NOTE_GM107_IDLE_POST: u32 = 0x4747_002a; // wait_gr_idle after unload
// GM107 GR-init tail (nouveau gm107_gr_init, last writes after the broadcast/geometry
// writes). hwtest 6: `0x400500` read 0 on the die (power-on default - nothing on this
// path writes it; the only writers are the GV100 `gr_load_sequence` / `gr_unload`), so
// GR never got FIFO access, ENG_STATUS ctx_status stayed INVALID and FECS was never
// asked to load TSG 2. Read at the end of activate_legacy so the state is visible even
// when the golden bailed early.
const NOTE_GM107_TAIL_GR_FIFO: u32 = 0x4747_002b; // 0x400500 (expect 0x00010001)
const NOTE_GM107_TAIL_DISABLE: u32 = 0x4747_002c; // 0x400100
const NOTE_GM107_TAIL_INTR: u32 = 0x4747_002d; // 0x40013c (stock 0x003901f3)
const NOTE_GM107_TAIL_FECS_CTRL: u32 = 0x4747_002e; // 0x409c24 (stock 0x000e0000)
const NOTE_GM107_TAIL_PFIFO: u32 = 0x4747_002f; // 0x2140 (left 0: we poll)
// Registers checked against nouveau/nvgpu and deliberately NOT written (see
// gr_golden::gr_init_tail_gm107): clock-gating gate, FECS ctx_xfer status, GPCCS
// GPC/TPC mask, nvgpu gr_pri_gpcs_tpcs_sm_dbgr_control0.
const NOTE_GM107_CHK_GATE: u32 = 0x4747_0070; // 0x406000
const NOTE_GM107_CHK_XFER: u32 = 0x4747_0071; // 0x409c00
const NOTE_GM107_CHK_TPCMASK: u32 = 0x4747_0072; // 0x41ac94
const NOTE_GM107_CHK_SMDBGR: u32 = 0x4747_0073; // 0x419e10
// PMC_ENABLE (0x200) at the two activate-side stages. The other two stage notes live in
// adapter_start (4c470008 = warm-stock, first BAR0 read; 4c470009 = after boot_gm10x_ctxsw),
// so the four together show where GM107 leaves the copy-engine bits down (hwtest 7: CE0
// bit 6 and GRCE bit 21 in reset vs stock, GRCE sharing GR's runlist 0).
const NOTE_GM107_PMC_GOLDEN: u32 = 0x4747_0074; // 0x200 after the golden + CE resets
const NOTE_GM107_PMC_END: u32 = 0x4747_0075; // 0x200 at the end of activate_legacy

// hwtest 8 lead: the channel CCSR words. CCSR(2) (`0x800014`) reads `0x12000000` on this die
// (and so do chid 0/1/2), which in the `hw_ccsr_gk20a.h` field layout (enable = bit 0,
// enable_set = bit 10, enable_clr = bit 11, runlist = bits 16-19, status = bits 24-27, busy =
// bit 28) means: enable CLEAR, status 2 = PENDING_CTX_RELOAD, busy. Note the enable write and
// then CCSR(2) at each stage of the CUDA-context bring-up to find where the enable bit is lost
// (or whether it was ever set). `0x800014` is `CCSR_BASE + 4 + 8 * 2`.
const CCSR_CH2_STATUS: u64 = 0x80_0014;
const NOTE_CCSR_EN_CHID: u32 = 0x4747_0080; // channel handed to enable()
const NOTE_CCSR_EN_WRITTEN: u32 = 0x4747_0081; // exact word written to CCSR(ch)
const NOTE_CCSR_EN_STATUS: u32 = 0x4747_0082; // CCSR(ch) read back after the write
const NOTE_CCSR_POST_SUBMIT: u32 = 0x4747_0083; // CCSR(2) after the runlist 0 submit
const NOTE_CCSR_POST_KICK: u32 = 0x4747_0084; // CCSR(2) as our submit returns to RM (GP_PUT kick
    // + doorbell are host-side, so this is the closest in-driver point)
const NOTE_CCSR_IN_WAIT: u32 = 0x4747_0085; // CCSR(2) in service_interrupts (the host's wait)
const NOTE_RL0_BASE: u32 = 0x4747_0086; // 0x2280 runlist 0 base (4K units)
const NOTE_RL0_INFO: u32 = 0x4747_0087; // 0x2284 runlist 0 info (count, pending at bit 20)
const NOTE_RL0_PRE_ENG_STATUS: u32 = 0x4747_0088; // 0x2640 before our first runlist-0 submit
const NOTE_RL0_OUR_BASE: u32 = 0x4747_0089; // the buffer we submitted (base >> 12)
const NOTE_RL0_OUR_COUNT: u32 = 0x4747_008a; // the entry count we submitted
const NOTE_RL0_BRANCH: u32 = 0x4747_008b; // 1 = legacy per-group headers, 2 = volta loop
const NOTE_RL0_N: u32 = 0x4747_008c; // channels collected for this submit
const NOTE_PBDMA_ENABLE: u32 = 0x4747_008d; // 0x204 PBDMA enable, end of activate_legacy
const NOTE_PBDMA_MAP0: u32 = 0x4747_008e; // 0x2390 PBDMA0 -> runlist map
const NOTE_PBDMA_MAP1: u32 = 0x4747_00ee; // 0x2394 PBDMA1 -> runlist map
const NOTE_RL0_ENTRY_BASE: u32 = 0x4747_0090; // + i*2 = entry lo, + i*2+1 = entry hi, i < 16
const NOTE_RL4_BASE: u32 = 0x4747_0100; // 0x22a0 runlist 4 base (4K units)
const NOTE_RL4_INFO: u32 = 0x4747_0101; // 0x22a4 runlist 4 info (count, pending)
const NOTE_RL4_ENTRY_BASE: u32 = 0x4747_0102; // + i*2 = entry lo, + i*2+1 = entry hi, i < 16
// hwtest 12: Maxwell has no doorbell, so the host only sees work through GP_PUT in the
// channel's USERD. These note both ends for chid 2: what RAMFC tells the GPU, and what the
// host reaches through BAR1 at (`0x2254` offset + chid * 0x200).
const NOTE_CH2_RAMFC_USERD_LO: u32 = 0x4747_00f0; // inst + 0x08
const NOTE_CH2_RAMFC_USERD_HI: u32 = 0x4747_00f1; // inst + 0x0c
const NOTE_CH2_RAMFC_GPBASE_LO: u32 = 0x4747_00f2; // inst + 0x48 (RAMFC GP_BASE)
const NOTE_CH2_RAMFC_GPBASE_HI: u32 = 0x4747_00f3; // inst + 0x4c
const NOTE_CH2_USERD_GPGET: u32 = 0x4747_00f4; // host USERD + 0x88
const NOTE_CH2_USERD_GPPUT: u32 = 0x4747_00f5; // host USERD + 0x8c
const NOTE_CH2_HOST_USERD: u32 = 0x4747_00f6; // that USERD address
const NOTE_PFIFO_BAR1_BASE: u32 = 0x4747_00f7; // 0x2254
// hwtest 13: PBDMA0 holds a loaded channel (signature 0xface) that never fetches. Dump chid
// 0's RAMFC word by word (nouveau's `gk104_chan_ramfc_write` is the reference), dump PBDMA0's
// own register block, and read back the GP_BASE page tables.
const NOTE_CH0_RAMFC_BASE: u32 = 0x4747_0200; // + i = inst + i*4, i < 64
const NOTE_PBDMA0_DUMP_BASE: u32 = 0x4747_0300; // + i = 0x40000 + i*4, i < 85
const NOTE_FIFO_PBDMA_STATUS0: u32 = 0x4747_00f8; // hw_fifo_gk20a.h 0x3080 + 0*4
const NOTE_FIFO_PBDMA_STATUS1: u32 = 0x4747_00f9; // hw_fifo_gk20a.h 0x3080 + 1*4
const NOTE_PT_WALK_BASE: u32 = 0x4747_0400; // + slot*8, see `note_pt_walk`
const NOTE_CH_PDB_WORDS_BASE: u32 = 0x4747_0440; // + slot*8 + i = inst + 0x200 + i*4, i < 6
const NOTE_GOLDEN_PT_BASE: u32 = 0x4747_0500; // walker control: GOLDEN_CTX_VA walk
// hwtest 18: FECS times out (0x409c18 watchdog) loading chid 0's GR context
// (0x2640 ctx_status LOAD) after SET_OBJECT. Walk chid 0's own tree for the ctx
// VA (inst +0x210/+0x214) and the buffer VAs the saved golden image header
// points at, dump the image head when the ctx VA resolves, and note the FECS
// mailboxes / current / next / watchdog and GPCCS at the hang.
const NOTE_GR_CTX_WALK_BASE: u32 = 0x4747_0600; // + slot*8: ctx, bundle, pagepool, attrib
const NOTE_CTX_IMAGE_BASE: u32 = 0x4747_0620; // + i = ctx image head, i < 64 (0x100 bytes)
// hwtest 20: FECS/GPCCS moved to 0x680+ (the 64-word ctx header dump ran to 0x65f).
const NOTE_FECS_MAILBOX_BASE: u32 = 0x4747_0680; // + i = 0x409800 + i*4, i < 8
const NOTE_FECS_WATCHDOG: u32 = 0x4747_0688; // 0x409c18
const NOTE_FECS_CURCTX: u32 = 0x4747_0689; // 0x409b00
const NOTE_FECS_NEXTCTX: u32 = 0x4747_068a; // 0x409b04
const NOTE_GPCCS_DUMP_BASE: u32 = 0x4747_0690; // + i = 0x41a800 + i*4, i < 8
const NOTE_GOLDEN_IMAGE_BASE: u32 = 0x4747_0700; // + i = golden image head, i < 64 (0x100 bytes)
// hwtest 20: golden-space walk of the 3 CB VAs (the real PTEs behind the golden
// image's CB registers) and the bind-path diagnostics written by uvm_node.
const NOTE_GOLDEN_CB_WALK_BASE: u32 = 0x4747_0840; // + slot*8: bundle, pagepool, attrib
const NOTE_CB_COMMIT_BASE: u32 = 0x4747_0900; // hwtest 21: readback of the 16 core CB regs
// hwtest 22: ctxctl debug dump (FECS/GPCCS/GPC1 at +u*16, nouveau offsets) + FECS PC ICD.
const NOTE_CTXCTL_BASE: u32 = 0x4747_0a00; // + u*16 + k, u: FECS/GPCCS/GPC1, k: 12 offsets
// hwtest 26: proper ICD PC sampling (cmd 0x1508, ICD_RDATA +0x20c) + RAMFC +0x84 fix.
const NOTE_FECS_PC_ICD: u32 = 0x4747_0c00; // 16 PC samples
const NOTE_FECS_SP_ICD: u32 = 0x4747_0c10; // SP (cmd 0x1408)
const NOTE_GPCCS_PC_ICD: u32 = 0x4747_0c20; // 8 samples
const NOTE_RAMFC_84_FIX: u32 = 0x4747_0c30; // readback after clearing bit 30
const NOTE_RAMFC_84_HANG: u32 = 0x4747_0c31; // hwtest 27: +0x84 for chid 0 at the hang
// hwtest 25: patch list + priv access map header readback and channel-tree walks.
const NOTE_PATCH_PRIV_HEADER_BASE: u32 = 0x4747_0b10; // +0x10,+0x14,+0x18,+0xa0,+0xa4,+0xa8
const NOTE_PATCH_PRIV_WALK_BASE: u32 = 0x4747_0b20; // +0: patch VA, +8: priv map VA
const NOTE_RL_CH_GROUP_BASE: u32 = 0x4747_00b0; // + (chid & 0x1f) = that channel's TSG id
const NOTE_RL_CH_CTX_LO_BASE: u32 = 0x4747_00c0; // + (chid & 0x1f) = inst + 0x210 (GR ctx lo)
const NOTE_RL_CH_CTX_HI_BASE: u32 = 0x4747_00e0; // + (chid & 0x1f) = inst + 0x214 (GR ctx hi)

const USERMODE_DOORBELL_REG: u64 = 0x81_0090;
/// GV100 internal CE scrubber channel: CE3 (`runlist 7`) has PCE 1 in 1:1 default mode
/// and PCE 1 + PCE 8 in NVLink mode (`GV100_NVLINK_PCE2LCE`). Reserved top TSG/ChID `0xffe`.
const SCRUB_RUNLIST: u32 = 7;
const SCRUB_TSG: u16 = 0xffe;
const SCRUB_CHID: u16 = 0xffe;
const SCRUB_GPFIFO_ENTRIES: u32 = 512;
const SCRUB_GPFIFO_VA: u64 = 0x1_0000_0000;
const SCRUB_PB_VA: u64 = 0x1_0000_1000;
const SCRUB_SEM_VA: u64 = 0x1_0000_2000;

const MMU_INVALIDATE_PDB_REG: u64 = 0x10_0cb8;
const MMU_INVALIDATE_REG: u64 = 0x10_0cbc;
const MMU_INVALIDATE_UPPER_REG: u64 = 0x10_0cec;
// hwtest 23: golden CB VAs moved to the STOCK VAs so the replayed CB register
// values stay verbatim (bundle 0x1_0001_d000/0x3000, pagepool 0x1_000a_0000/0x20000,
// attrib 0x1_0020_0000/0x982c00). Same constants feed ensure_globals_mapped.
const GOLDEN_BUNDLE_CB_VA: u64 = 0x1_0001_d000;
const GOLDEN_BUNDLE_CB_SIZE: u32 = 0x3000;
const GOLDEN_PAGEPOOL_VA: u64 = 0x1_000a_0000;
const GOLDEN_PAGEPOOL_SIZE: u64 = 0x2_0000;
const GOLDEN_CTX_VA: u64 = 0x1_0040_0000;
const GOLDEN_ATTRIB_CB_VA: u64 = 0x1_0020_0000;
const GOLDEN_ATTRIB_CB_SIZE: u32 = 0x98_2c00;
// hwtest 25: per-channel patch buffer (26 (reg,val) pairs = the CB commit with the
// channel's VAs) and priv access map. 29an: moved off stock's channel-space VAs
// (0x4_004d_e000 / 0x4_003a_0000): CUDA's own allocations land there in our VA spaces,
// the globals mapper keeps their PTEs, and FECS read CUDA memory as the map (29am).
// Placed after the attrib CB (ends 0x1_00b8_2c00) in the range the CBs already use.
const GOLDEN_PATCH_BUF_VA: u64 = 0x1_00c0_0000;
const GOLDEN_PATCH_BUF_SIZE: u64 = 0x1000;
const GOLDEN_PRIV_MAP_VA: u64 = 0x1_0100_0000;
const GOLDEN_PRIV_MAP_SIZE: u64 = 0x8_0000;

const PRAMIN_WIN_REG: u64 = 0x1700;
const PRAMIN_BASE: u64 = 0x70_0000;
const BUS_FLUSH_REG: u64 = 0x7_0000;
const TIMER_LO_REG: u64 = 0x9400;
const TIMER_HI_REG: u64 = 0x9410;
const CCSR_BASE: u64 = 0x80_0000;
const RUNLIST_BASE_REG: u64 = 0x2270;
const RUNLIST_SUBMIT_REG: u64 = 0x2274;
const SCHED_DISABLE_REG: u64 = 0x2630;
const TSG_PREEMPT_REG: u64 = 0x2634;
const RUNLIST_PREEMPT_REG: u64 = 0x2638;
const MAX_RUNLISTS: usize = 16;
const RUNLIST_BYTES: u64 = 0x2_0000;

/// Per-TSG runlist tracking entry for clean preemption/teardown without a 64-TSG cap.
#[derive(Clone, Copy)]
pub struct TsgTrack {
    pub tsg_id: u32,
    pub runlist: u8,
}

/// Per-TSG copy of the golden GR MAIN context buffer in VRAM (`_nv033210rm`).
#[derive(Clone, Copy)]
pub struct TsgGrCtx {
    pub active: bool,
    pub group_id: u32,
    pub vram: u64,
}

/// Internal GV100 Copy Engine (`0xC3B5`) channel state for physical-VRAM zero-scrubbing
/// (`NV01_MEMORY_LOCAL_USER` `0x40`) and fast golden GR context cloning.
/// Outcome of an internal GV100 CE scrub/copy request.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum ScrubCeOutcome {
    /// CE operation completed cleanly.
    Done,
    /// CE scrubber is unavailable (never initialized or cleanly retired); no CE work is in flight,
    /// so PRAMIN fallback is safe where permitted.
    Unavailable,
    /// A timed-out CE operation could not be retired (`TSG_PREEMPT`/runlist `PENDING` or channel
    /// busy/loaded remained set). CE work may still write to VRAM; callers must fail closed and
    /// must not fall back to PRAMIN or publish/reuse the range until retirement succeeds.
    RetirePending,
}

#[derive(Clone, Copy)]
pub struct ScrubCeState {
    pub active: bool,
    pub retire_pending: bool,
    pub inst_vram: u64,
    pub userd_vram: u64,
    pub gpfifo_vram: u64,
    pub pb_vram: u64,
    pub sem_vram: u64,
    pub gp_put: u32,
    pub seq: u32,
}

impl ScrubCeState {
    pub const fn empty() -> Self {
        Self {
            active: false,
            retire_pending: false,
            inst_vram: 0,
            userd_vram: 0,
            gpfifo_vram: 0,
            pb_vram: 0,
            sem_vram: 0,
            gp_put: 0,
            seq: 0,
        }
    }
}

/// One GV100 hardware P2P peer slot (`peer_id` in `0..8`, NVLink HSHUB or PCIe Mailbox).
#[derive(Clone, Copy)]
pub struct P2pPeerSlot {
    pub remote_gpu_id: u32,
    pub remote_peer_id: u8,
    pub refcount: u32,
    pub is_nvlink: bool,
}

impl P2pPeerSlot {
    pub const fn empty() -> Self {
        Self {
            remote_gpu_id: 0,
            remote_peer_id: 0,
            refcount: 0,
            is_nvlink: false,
        }
    }
}

/// Active hardware architecture HAL mode for one `LiveEngine` instance.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EngineArchMode {
    Maxwell(ChipId),
    Pascal(ChipId),
    VoltaGv100,
    #[allow(dead_code)]
    GspRm(ArchFamily),
}

impl EngineArchMode {
    pub const fn is_legacy_8b_runlist(self) -> bool {
        matches!(self, Self::Maxwell(_) | Self::Pascal(_))
    }

    pub const fn is_maxwell(self) -> bool {
        matches!(self, Self::Maxwell(_))
    }

    pub const fn is_pascal(self) -> bool {
        matches!(self, Self::Pascal(_))
    }
}

/// Computes `(vram_cursor, vram_floor, video_last)` from the GPU's real hardware usable VRAM
/// (`placement::Placement::usable`, read from `0x100ce0`):
/// - Top 48 MiB (`0x0300_0000`) holds first-open reserved/placement/WPR/PMU surfaces + NVENC ucode.
/// - `[usable - 512 MiB .. usable - 48 MiB)` is the downward `LiveEngine` allocator window.
/// - `[0 .. usable - 512 MiB)` is the RM user video heap.
///
/// On 32 GiB V100 (`0x8_0000_0000`) this yields `(0x7_fd00_0000, 0x7_e000_0000, 0x7_dfff_ffff)`.
/// On 16 GiB V100 (`0x4_0000_0000`) this yields `(0x3_fd00_0000, 0x3_e000_0000, 0x3_dfff_ffff)`.
pub(crate) const fn gv100_vram_window(vram_usable: u64) -> (u64, u64, u64) {
    let top = if vram_usable >= 0x4000_0000 {
        vram_usable
    } else {
        0x8_0000_0000
    };
    let cursor = top - 0x0300_0000;
    let floor = top - 0x2000_0000;
    (cursor, floor, floor - 1)
}

/// hwtest 22: golden-path BAR0 write log (reg, value) for dmesg diffing against
/// handoff/stock-golden-commit.txt. Module-level so `wr32` keeps `&self`; one
/// log across engines is fine for the single-die hwtest rig.
struct GwLog {
    on: bool,
    n: u32,
    entries: [(u32, u32); 8192],
}

const GW_LOG_CAP: u32 = 8192;

static mut GW_LOG: GwLog = GwLog { on: false, n: 0, entries: [(0, 0); 8192] };

/// Live hardware state of one initialized GPU behind the RM API node.
pub struct LiveEngine {
    pub active: bool,
    pub gpu_id: u32,
    pub pci: *mut c_void,
    pub arch_mode: EngineArchMode,
    pub bar1_identity_base: u64,
    pub num_channels: u32,
    /// Top-down internal VRAM allocator (instance blocks, dummy page, runlists).
    pub vram_cursor: u64,
    pub vram_floor: u64,
    pub dummy_page: u64,
    /// Lazily-allocated GV100 MMU v2 root page directory (`PDE3`) for the RM-managed
    /// default VA space (used by `libnvcuvid.so.1` / `libnvidia-encode.so.1` channels).
    pub rm_default_pdb: u64,
    /// Two alternating runlist VRAM buffers per runlist `[runlist][buf_idx]`.
    pub runlist_bufs: [[u64; 2]; MAX_RUNLISTS],
    pub runlist_flip: [u8; MAX_RUNLISTS],
    pub runlist_active: u32,
    pub runlist_write_pos: u32,
    pub runlist_entries: u32,
    /// hwtest 9: `0x2640` (GR ENG_STATUS) is noted once before the first runlist-0 submit, to
    /// tell a stale warm-stock "TSG 2" from one our own scheduling produced.
    pub rl0_pre_submit_noted: bool,
    /// Active PRAMIN window saved value during `instance_begin`..`instance_end`.
    pub saved_pramin: u32,
    pub pramin_depth: u32,
    /// FECS-queried context buffer sizes (MAIN, PATCH, PM, etc.).
    pub gr_ctx_sizes: [ContextBuffer; CONTEXT_BUFFERS],
    pub gr_ctx_count: usize,
    /// Backing VRAM physical address of the immutable FECS-saved golden GR context image.
    pub gr_ctx_vram: u64,
    /// Per-TSG copies of the golden GR MAIN context buffer so concurrent processes/contexts
    /// never clobber each other's PGRAPH context state.
    pub tsg_gr_ctxs: KernelVec<TsgGrCtx>,
    /// Backing VRAM physical addresses of the global GR circular buffers
    /// (`BUNDLE_CB`, `PAGEPOOL`, `ATTRIBUTE_CB`) mapped into every GR channel VA space.
    pub bundle_cb_phys: u64,
    pub pagepool_phys: u64,
    pub attrib_cb_phys: u64,
    /// hwtest 25: per-channel patch buffer (26-entry CB commit list) and priv access
    /// map, mapped into the channel VA space and referenced by the ctx header.
    pub patch_buf_phys: u64,
    pub priv_map_phys: u64,
    /// Tracking state for clean preemption/unbind on `deactivate()` (unbounded TSG/ChIDs).
    pub used_runlists: u32,
    pub tracked_tsgs: KernelVec<TsgTrack>,
    pub tracked_channels: KernelVec<u32>,
    /// Blocks of the VRAM window handed back (UVM tree pages of a destroyed VA space):
    /// reused by `alloc_vram` before the cursor moves down. See [`VramHole`].
    pub vram_holes: KernelVec<VramHole>,
    /// Storm-guarded PGRAPH-only (`0x1000`) IRQ servicer (armed only when `live_pci_irq=1`).
    pub irq_servicer: StormGuardedServicer,
    pub irq_armed: bool,
    pub irq_handle: *mut c_void,
    pub bound_irq_handle: *mut c_void,
    pub bound_irq_gen: u64,
    /// Internal GV100 Copy Engine (`0xC3B5`) VRAM scrubber & golden-ctx copier channel.
    pub scrub_ce: ScrubCeState,
    /// Packed key of the last GV100 `NV_CE_PCE2LCE_CONFIG(0..8)` map programmed after NVLink training.
    pub ce_pce2lce_key: u64,
    /// BAR1 PDE1 VRAM address & extended directory range `[4..bar1_ext_dir_end)` for cleanup.
    pub bar1_ext_pde1: u64,
    pub bar1_ext_dir_end: u32,
    /// VRAM bytes the extended BAR1 identity window maps from 0 (0: only bar1_bringup's window).
    pub bar1_ext_bytes: u64,
    /// GV100 hardware replayable MMU fault buffer ring (`0x100e38..0x100e48`).
    pub fault_ring: ReplayableFaultRing,
    pub fault_ring_phys: u64,
    pub fault_ring_cpu: *mut c_void,
    pub fault_ring_dev: *mut c_void,
    pub fault_ring_entries: u32,
    /// Persistent kernel UVM CE channel entries per runlist so RM user runlist
    /// rebuilds (`runlist_begin`) preserve stock `nvidia-uvm.ko`'s paging channels.
    pub uvm_rl_entries: [KernelVec<(u16, u16, u64, u64)>; MAX_RUNLISTS],
    /// hwtest 12: instance block address of each of chid 0..8, recorded by
    /// `channel_scheduled`, so the CtxCreate wait can read that channel's RAMFC USERD /
    /// GP_BASE (Maxwell has no doorbell: the host only sees GP_PUT in the USERD).
    pub chid_inst: [u64; 8],
    /// hwtest 14: page directory the golden context was mapped in, kept so the CtxCreate wait
    /// can re-run the walker on a VA known to be mapped (the walker control).
    pub golden_pdb: u64,
    /// GV100 hardware PCIe P2P Mailbox / NVLink HSHUB peer table (`0..8`).
    pub p2p_peers: [P2pPeerSlot; 8],
    /// GV100 NVLink 2.0 MINION ready flag, one-time PHY/PLL init flag, and per-link peer topology.
    pub nvlink_ready: bool,
    pub nvlink_phy_init_done: bool,
    pub nvlink_links: [nv_rs_core::gpu::nvlink::NvlinkLiveLinkInfo; 6],
    /// MIG / SMC partition manager (`KMIGMGR`: disabled on GV100/Maxwell/Pascal, enabled on Ampere+).
    pub mig_mgr: KernelMigManager,
    /// Dynamic PMU clock/P-state, power, thermal, and fan control loop state.
    pub clock_perf: ClockPerfTable,
    pub power_policy: PowerPolicyState,
    pub thermal_policy: ThermalPolicyState,
    pub fan_policy: FanPolicyState,
    pub last_pmu_rpc: [u8; 16],
    pub last_throttle: ThermalThrottleLevel,
}

impl LiveEngine {
    pub const fn new() -> Self {
        Self {
            active: false,
            gpu_id: 0,
            pci: core::ptr::null_mut(),
            arch_mode: EngineArchMode::VoltaGv100,
            bar1_identity_base: 0,
            num_channels: 0x1000,
            vram_cursor: 0x7_fd00_0000,
            vram_floor: 0x7_e000_0000,
            dummy_page: 0,
            rm_default_pdb: 0,
            runlist_bufs: [[0; 2]; MAX_RUNLISTS],
            runlist_flip: [0; MAX_RUNLISTS],
            rl0_pre_submit_noted: false,
            runlist_active: 0,
            runlist_write_pos: 0,
            runlist_entries: 0,
            saved_pramin: 0,
            pramin_depth: 0,
            gr_ctx_sizes: [ContextBuffer {
                size: 0,
                alignment: 0,
            }; CONTEXT_BUFFERS],
            gr_ctx_count: 0,
            gr_ctx_vram: 0,
            tsg_gr_ctxs: KernelVec::new(),
            bundle_cb_phys: 0,
            pagepool_phys: 0,
            attrib_cb_phys: 0,
            patch_buf_phys: 0,
            priv_map_phys: 0,
            used_runlists: 0,
            tracked_tsgs: KernelVec::new(),
            tracked_channels: KernelVec::new(),
            vram_holes: KernelVec::new(),
            irq_servicer: StormGuardedServicer::new(PMC_BIT_PGRAPH),
            irq_armed: false,
            irq_handle: core::ptr::null_mut(),
            bound_irq_handle: core::ptr::null_mut(),
            bound_irq_gen: 0,
            scrub_ce: ScrubCeState::empty(),
            ce_pce2lce_key: u64::MAX,
            bar1_ext_pde1: 0,
            bar1_ext_dir_end: 0,
            bar1_ext_bytes: 0,
            fault_ring: ReplayableFaultRing::new(),
            fault_ring_phys: 0,
            fault_ring_cpu: core::ptr::null_mut(),
            fault_ring_dev: core::ptr::null_mut(),
            fault_ring_entries: 0,
            uvm_rl_entries: [const { KernelVec::new() }; MAX_RUNLISTS],
            chid_inst: [0; 8],
            golden_pdb: 0,
            p2p_peers: [P2pPeerSlot::empty(); 8],
            nvlink_ready: false,
            nvlink_phy_init_done: false,
            nvlink_links: [nv_rs_core::gpu::nvlink::NvlinkLiveLinkInfo {
                active: false,
                remote_gpu_id: 0,
                remote_link: 0,
            }; 6],
            mig_mgr: KernelMigManager::gv100_disabled(),
            clock_perf: ClockPerfTable::gv100_default(),
            power_policy: PowerPolicyState::gv100_default(),
            thermal_policy: ThermalPolicyState::gv100_default(),
            fan_policy: FanPolicyState::passive_board(),
            last_pmu_rpc: [0; 16],
            last_throttle: ThermalThrottleLevel::Nominal,
        }
    }

    fn record_channel(&mut self, channel: u32) {
        if !self.tracked_channels.as_slice().contains(&channel) {
            let _ = self.tracked_channels.push(channel);
        }
    }

    fn record_tsg(&mut self, tsg_id: u32, runlist: u8) {
        for slot in self.tracked_tsgs.iter_mut() {
            if slot.tsg_id == tsg_id {
                slot.runlist = runlist;
                return;
            }
        }
        let _ = self.tracked_tsgs.push(TsgTrack { tsg_id, runlist });
    }

    fn tsg_runlist_of(&self, tsg_id: u32) -> Option<u8> {
        self.tracked_tsgs
            .iter()
            .find(|t| t.tsg_id == tsg_id)
            .map(|t| t.runlist)
    }

    pub fn clear_and_free(&mut self) {
        self.tsg_gr_ctxs.clear_and_free();
        self.tracked_tsgs.clear_and_free();
        self.tracked_channels.clear_and_free();
        self.vram_holes.clear_and_free();
        for rl in self.uvm_rl_entries.iter_mut() {
            rl.clear_and_free();
        }
    }

    /// Allocates a coherent 16 KiB sysmem ring and enables GV100 replayable MMU fault
    /// buffer queue 1 (`0x100e38..0x100e48`).
    #[inline(never)]
    pub fn enable_replayable_fault_buffer(&mut self) {
        if !self.active || self.pci.is_null() || self.fault_ring.enabled {
            return;
        }
        let mut phys = 0u64;
        let mut cpu: *mut c_void = core::ptr::null_mut();
        let mut dev: *mut c_void = core::ptr::null_mut();
        let mut entries = 0u32;
        if unsafe {
            nv_rs_uvm_alloc_fault_ring(self.gpu_id, &mut phys, &mut cpu, &mut dev, &mut entries)
        } != 0
        {
            return;
        }
        let mut ring = self.fault_ring;
        if ring.enable(self, phys, entries, false).is_ok() {
            self.fault_ring = ring;
            self.fault_ring_phys = phys;
            self.fault_ring_cpu = cpu;
            self.fault_ring_dev = dev;
            self.fault_ring_entries = entries;
            unsafe { nv_rs_uvm_fault_poll_start() };
        } else {
            unsafe { nv_rs_uvm_free_fault_ring(dev, cpu, phys) };
        }
    }

    /// Disables replayable MMU fault buffer queue 1 and frees the ring backing memory.
    #[inline(never)]
    pub fn disable_replayable_fault_buffer(&mut self) {
        unsafe { nv_rs_uvm_fault_poll_stop() };
        if self.arch_mode.is_pascal() && !self.pci.is_null() {
            if let Ok(op) =
                mmu_v2_pascal::fault_intr_mmio(mmu_v2_pascal::PASCAL_FAULT_QUEUE_REPLAYABLE, false)
            {
                self.exec_legacy_mmio(op);
            }
            self.fault_ring.enabled = false;
        } else if self.fault_ring.enabled && !self.pci.is_null() {
            let mut ring = self.fault_ring;
            let _ = ring.disable(self);
            self.fault_ring = ring;
        } else {
            self.fault_ring.enabled = false;
        }
        if !self.fault_ring_cpu.is_null() || !self.fault_ring_dev.is_null() {
            let dev = self.fault_ring_dev;
            let cpu = self.fault_ring_cpu;
            let phys = self.fault_ring_phys;
            self.fault_ring_dev = core::ptr::null_mut();
            self.fault_ring_cpu = core::ptr::null_mut();
            self.fault_ring_phys = 0;
            self.fault_ring_entries = 0;
            unsafe { nv_rs_uvm_free_fault_ring(dev, cpu, phys) };
        }
    }

    /// Services pending GV100 replayable MMU faults from the hardware ring.
    /// Caller must serialize with `nv_rs_uvm_lock`.
    #[inline(never)]
    pub fn service_replayable_faults(
        &mut self,
        mapper: &mut impl FaultPageMapper,
    ) -> Option<ServiceSummary> {
        if !self.active
            || self.pci.is_null()
            || !self.fault_ring.enabled
            || self.fault_ring_cpu.is_null()
            || self.fault_ring_entries == 0
        {
            return None;
        }
        let entries = unsafe {
            core::slice::from_raw_parts_mut(
                self.fault_ring_cpu.cast::<[u32; 8]>(),
                self.fault_ring_entries as usize,
            )
        };
        let mut ring = self.fault_ring;
        let pending = matches!(ring.has_pending_faults(self, entries), Ok(true));
        if !pending {
            self.fault_ring = ring;
            return None;
        }
        let scratch = unsafe { &mut *core::ptr::addr_of_mut!(FAULT_BATCH_SCRATCH) };
        mapper.set_faulting_gpu(self.gpu_id);
        let res = ring.service_batch(self, entries, scratch, mapper).ok();
        self.fault_ring = ring;
        res
    }

    /// Arms storm-guarded PGRAPH-only (`0x1000`) PCI interrupts when `live_pci_irq=1`.
    #[inline(never)]
    pub fn arm_pgraph_irq(&mut self) {
        // with nvdriver's own interrupt service off, the GV100's engine non-stall interrupts still become RM events
        // (ga10x_events.rs) on the GPU's cold IRQ owner
        #[cfg(not(nv_rs_edu_guest))]
        if self.active
            && !self.pci.is_null()
            && !unsafe { nv_rs_live_pci_irq() }
            && self.irq_handle.is_null()
            && matches!(self.arch_mode, EngineArchMode::VoltaGv100)
        {
            let (raw, r#gen) = lookup_cold_irq_handle(self.pci);
            if !raw.is_null()
                && r#gen != 0
                && unsafe { crate::ga10x_events::gv100_alone(raw, self.pci, self.gpu_id) } == 0
            {
                self.irq_handle = raw;
            }
            return;
        }
        if !self.active || self.pci.is_null() || !unsafe { nv_rs_live_pci_irq() } {
            return;
        }
        self.disarm_pgraph_irq();
        let mut servicer = StormGuardedServicer::new(PMC_BIT_PGRAPH);
        let _ = StormGuardedServicer::mask_all(self);
        let _ = servicer.thread_service(self);
        self.irq_servicer = servicer;
        if self.irq_servicer.active_mask != 0 && self.irq_servicer.stuck_mask == 0 {
            let (raw, r#gen) = lookup_cold_irq_handle(self.pci);
            if !raw.is_null() && r#gen != 0 {
                let err = if self.bound_irq_handle == raw && self.bound_irq_gen == r#gen {
                    0
                } else if matches!(self.arch_mode, EngineArchMode::VoltaGv100)
                    && cfg!(not(nv_rs_edu_guest))
                {
                    // on a GV100 the GA10x event code's callbacks wrap these and add RM events from the engines'
                    // non-stall interrupts (ga10x_events.rs)
                    #[cfg(not(nv_rs_edu_guest))]
                    {
                        unsafe {
                            crate::ga10x_events::gv100_chain(
                                raw,
                                self.pci,
                                self.gpu_id,
                                &LIVE_IRQ_OPS,
                                (self as *mut Self).cast(),
                            )
                        }
                    }
                    #[cfg(nv_rs_edu_guest)]
                    {
                        unsafe { nv_rs_irq_bind(raw, &LIVE_IRQ_OPS, (self as *mut Self).cast()) }
                    }
                } else {
                    unsafe { nv_rs_irq_bind(raw, &LIVE_IRQ_OPS, (self as *mut Self).cast()) }
                };
                if err == 0 {
                    self.bound_irq_handle = raw;
                    self.bound_irq_gen = r#gen;
                    self.irq_handle = raw;
                    let arm_err = unsafe { nv_rs_irq_arm(raw) };
                    if arm_err != 0 {
                        unsafe { nv_rs_bringup_note(self.pci, NOTE_IRQ_STORM, arm_err as u32) };
                        self.disarm_pgraph_irq();
                    }
                } else {
                    unsafe { nv_rs_bringup_note(self.pci, NOTE_IRQ_STORM, err as u32) };
                }
            }
        } else {
            unsafe { nv_rs_bringup_note(self.pci, NOTE_IRQ_STORM, self.irq_servicer.stuck_mask) };
        }
    }

    /// Disarms all PMC interrupts and quiesces the bound Linux IRQ handle before teardown.
    #[inline(never)]
    pub fn disarm_pgraph_irq(&mut self) {
        if !self.irq_handle.is_null() {
            let handle = self.irq_handle;
            self.irq_handle = core::ptr::null_mut();
            unsafe {
                let _ = nv_rs_irq_quiesce(handle);
            }
        }
        if self.irq_armed && !self.pci.is_null() {
            let _ = StormGuardedServicer::mask_all(self);
        }
        self.irq_armed = false;
    }

    /// Hardirq top-half entry for `StormGuardedServicer` (masks `0x1000` in `0x180`).
    /// Uses `IrqTopIo` (`nv_rs_pci_*_irq`) so hard-IRQ context never acquires `p->access`.
    #[inline(never)]
    pub fn irq_top_half(&mut self) -> bool {
        if !self.irq_armed || self.pci.is_null() {
            return false;
        }
        let mut irq_io = IrqTopIo(self.pci);
        let servicer = self.irq_servicer;
        matches!(servicer.top_half(&mut irq_io), Ok(true))
    }

    /// Threaded bottom-half entry for `StormGuardedServicer` with storm-breaker telemetry.
    #[inline(never)]
    pub fn irq_thread_service(&mut self) {
        if !self.irq_armed || self.pci.is_null() {
            return;
        }
        let mut servicer = self.irq_servicer;
        if let Ok(outcome) = servicer.thread_service(self) {
            self.irq_servicer = servicer;
            if outcome.pgraph_serviced != 0 || outcome.sw_methods_serviced != 0 {
                unsafe { nv_rs_bringup_note(self.pci, NOTE_IRQ_SERVICED, outcome.pgraph_serviced) };
            }
            if outcome.stuck_mask != 0 {
                unsafe { nv_rs_bringup_note(self.pci, NOTE_IRQ_STORM, outcome.stuck_mask) };
                if self.irq_servicer.active_mask == 0 {
                    self.irq_armed = false;
                }
            }
        }
    }

    fn rd32(&self, offset: u64) -> u32 {
        let mut val = 0u32;
        if !self.pci.is_null() {
            unsafe {
                let _ = nv_rs_pci_read32(self.pci, offset, &mut val);
            }
        }
        val
    }

    fn wr32(&self, offset: u64, val: u32) {
        if !self.pci.is_null() {
            unsafe {
                let _ = nv_rs_pci_write32(self.pci, offset, val);
            }
        }
        // hwtest 22: append to the golden-path write log when active.
        {
            let log = unsafe { &mut *core::ptr::addr_of_mut!(GW_LOG) };
            if log.on && log.n < GW_LOG_CAP {
                log.entries[log.n as usize] = (offset as u32, val);
                log.n += 1;
            }
        }
    }

    fn alloc_vram(&mut self, bytes: u64, align: u64) -> Option<u64> {
        let align = align.max(0x1000);
        if !self.vram_holes.is_empty() {
            if let Some(addr) = self.take_vram_hole(bytes, align) {
                return Some(addr);
            }
            if self.release_held_vram() {
                if let Some(addr) = self.take_vram_hole(bytes, align) {
                    return Some(addr);
                }
            }
        }
        let next = self.vram_cursor.checked_sub(bytes)? & !(align - 1);
        if next < self.vram_floor {
            return None;
        }
        self.vram_cursor = next;
        Some(next)
    }

    /// A free block of exactly `bytes` at `align` from `vram_holes` (the callers' sizes
    /// repeat: 16 KiB roots and small page tables), or `None`.
    fn take_vram_hole(&mut self, bytes: u64, align: u64) -> Option<u64> {
        for hole in self.vram_holes.iter_mut() {
            if hole.bytes == bytes && hole.root == 0 && hole.addr % align == 0 {
                hole.bytes = 0;
                return Some(hole.addr);
            }
        }
        None
    }

    /// Frees the held blocks of every page directory no bound channel uses any more, with
    /// one TLB invalidate (all VA, all PDB) each, so a reused page-table page carries no
    /// cached translation. Returns whether anything was freed.
    fn release_held_vram(&mut self) -> bool {
        let mut freed = false;
        for i in 0..self.vram_holes.len() {
            let hole = self.vram_holes.as_slice()[i];
            if hole.bytes == 0 || hole.root == 0 || self.pdb_bound(hole.root) {
                continue;
            }
            for other in self.vram_holes.iter_mut() {
                if other.root == hole.root {
                    other.root = 0;
                }
            }
            self.flush_tlb(hole.root);
            freed = true;
        }
        freed
    }

    /// Whether a bound channel's instance block points at page directory `pdb_phys`:
    /// `PCCSR_CHANNEL_INST` (0x800000 + 8 * chid) bit 31 bound, bits 29:28 target, 27:0
    /// address >> 12 (`legacy_fifo::ccsr_bind_mmio`, nouveau gk104 fifo), and the PDB words
    /// at instance +0x200 (`inst_pdb_words`). A bound channel whose instance block is not in
    /// VRAM cannot be read through PRAMIN, so it counts as using the directory.
    fn pdb_bound(&self, pdb_phys: u64) -> bool {
        if !self.active || self.pci.is_null() {
            return true;
        }
        let (w200, w204, _, _) = self.inst_pdb_words(pdb_phys);
        for &ch in self.tracked_channels.as_slice() {
            let ccsr = self.rd32(CCSR_BASE + 8 * u64::from(ch));
            if ccsr & 0x8000_0000 == 0 {
                continue;
            }
            if (ccsr >> 28) & 3 != 0 {
                return true;
            }
            let inst = u64::from(ccsr & 0x0fff_ffff) << 12;
            if self.pramin_read32(inst + 0x200) & !0xfff == w200 & !0xfff
                && self.pramin_read32(inst + 0x204) == w204
            {
                return true;
            }
        }
        false
    }

    fn pramin_write32(&self, phys: u64, val: u32) {
        let saved = self.rd32(PRAMIN_WIN_REG);
        self.wr32(PRAMIN_WIN_REG, (phys >> 16) as u32);
        self.wr32(PRAMIN_BASE + (phys & 0xffff), val);
        self.wr32(PRAMIN_WIN_REG, saved);
    }

    fn pramin_read32(&self, phys: u64) -> u32 {
        let saved = self.rd32(PRAMIN_WIN_REG);
        self.wr32(PRAMIN_WIN_REG, (phys >> 16) as u32);
        let val = self.rd32(PRAMIN_BASE + (phys & 0xffff));
        self.wr32(PRAMIN_WIN_REG, saved);
        val
    }

    fn pramin_zero(&self, phys: u64, bytes: u64) {
        let saved = self.rd32(PRAMIN_WIN_REG);
        let mut off = 0u64;
        let mut cur_win = u32::MAX;
        while off < bytes {
            let addr = phys + off;
            let win = (addr >> 16) as u32;
            if win != cur_win {
                self.wr32(PRAMIN_WIN_REG, win);
                cur_win = win;
            }
            self.wr32(PRAMIN_BASE + (addr & 0xffff), 0);
            off += 4;
        }
        self.wr32(PRAMIN_WIN_REG, saved);
    }

    fn pramin_write64(&self, phys: u64, val: u64) {
        self.pramin_write32(phys, val as u32);
        self.pramin_write32(phys + 4, (val >> 32) as u32);
    }

    /// Copies `bytes` (4-byte aligned) of VRAM from `src` to `dst` via the BAR0 PRAMIN
    /// window in 256-byte chunks to minimize window switches while keeping stack tiny.
    #[inline(never)]
    fn pramin_copy(&self, dst: u64, src: u64, bytes: u64) {
        let saved = self.rd32(PRAMIN_WIN_REG);
        let mut buf = [core::mem::MaybeUninit::<u32>::uninit(); 64];
        let mut off = 0u64;
        while off < bytes {
            let chunk = ((bytes - off) / 4).min(64) as usize;
            let mut cur_win = u32::MAX;
            for (i, slot) in buf.iter_mut().take(chunk).enumerate() {
                let addr = src + off + (i as u64) * 4;
                let win = (addr >> 16) as u32;
                if win != cur_win {
                    self.wr32(PRAMIN_WIN_REG, win);
                    cur_win = win;
                }
                slot.write(self.rd32(PRAMIN_BASE + (addr & 0xffff)));
            }
            cur_win = u32::MAX;
            for (i, slot) in buf.iter().take(chunk).enumerate() {
                let addr = dst + off + (i as u64) * 4;
                let win = (addr >> 16) as u32;
                if win != cur_win {
                    self.wr32(PRAMIN_WIN_REG, win);
                    cur_win = win;
                }
                self.wr32(PRAMIN_BASE + (addr & 0xffff), unsafe { slot.assume_init() });
            }
            off += (chunk as u64) * 4;
        }
        self.wr32(PRAMIN_WIN_REG, saved);
    }

    /// Maps a contiguous VRAM range `[phys_base, phys_base + bytes)` at `va_base`
    /// (must lie within the single 512 MiB PDE0 window starting at `0x1_0000_0000`)
    /// using 4 KiB V2 PTEs.
    fn map_v2_range_in_pde0(
        &mut self,
        pde0: u64,
        va_base: u64,
        phys_base: u64,
        bytes: u64,
    ) -> Option<()> {
        let total_pages = bytes.div_ceil(0x1000);
        let mut mapped = 0u64;
        while mapped < total_pages {
            let va = va_base + mapped * 0x1000;
            let slot = (va >> 21) & 0xff;
            let pte_start = (va >> 12) & 0x1ff;
            let chunk = (512 - pte_start).min(total_pages - mapped);
            // Reuse existing PTE4K table for this PDE0 slot if already allocated.
            let pde0_entry_addr = pde0 + slot * 16 + 8;
            let existing = u64::from(self.pramin_read32(pde0_entry_addr))
                | (u64::from(self.pramin_read32(pde0_entry_addr + 4)) << 32);
            let pte4k = if (existing & 0x3) == 2 {
                (existing >> 8) << 12
            } else {
                let page = self.alloc_vram(0x1000, 0x1000)?;
                self.pramin_zero(page, 0x1000);
                self.pramin_write64(pde0_entry_addr, ((page >> 12) << 8) | 2);
                page
            };
            for i in 0..chunk {
                let phys = phys_base + (mapped + i) * 0x1000;
                self.pramin_write64(pte4k + (pte_start + i) * 8, ((phys >> 12) << 8) | 1);
            }
            mapped += chunk;
        }
        Some(())
    }

    /// Big-page shift for the Maxwell MMU v1, taken from hardware `NV_PFB_PRI_MMU_CTRL`
    /// (`0x100c80`) bit 0 (`vm_pg_size`): 0 = 128 KiB big pages (shift 17, each PDE covers
    /// 128 MiB), 1 = 64 KiB big pages (shift 16, 64 MiB). Read-only: RM leaves 128 KiB on
    /// GM107 (hwtest 4 read `0x00208000` on the die) and the driver never writes it.
    #[inline(never)]
    pub fn maxwell_big_page_shift(&self) -> u8 {
        mmu_v1::big_page_shift_from_mmuctl(self.rd32(u64::from(mmu_v1::NV_PFB_PRI_MMU_CTRL)))
    }

    /// Allocates a live page directory in VRAM:
    /// - Maxwell (`GM107`–`GM206`): 2-level MMU v1 PDE table (`mmu_v1`).
    /// - Pascal (`GP100`–`GP108`) & Volta (`GV100`): 5-level MMU v2 page directory.
    #[inline(never)]
    pub fn uvm_create_vas(&mut self) -> Option<(u64, u64)> {
        if !self.active || self.pci.is_null() {
            return None;
        }
        if self.arch_mode.is_maxwell() {
            // Maxwell MMU v1: 2-level 40-bit VA, 8-byte dual PDE table (16 KiB = 2048 PDEs,
            // covering VA < 2048 << (big_page_shift + 10) — 128 GiB at 64 KiB big pages,
            // 256 GiB at 128 KiB — past any VA in use). The PDE *index* is walked with
            // the hardware big-page shift in `uvm_map_range`.
            let pde = self.alloc_vram(0x4000, 0x1000)?;
            self.pramin_zero(pde, 0x4000);
            self.flush_bus();
            return Some((pde, pde));
        }
        let pde3 = self.alloc_vram(0x1000, 0x1000)?;
        let pde2 = self.alloc_vram(0x1000, 0x1000)?;
        let pde1 = self.alloc_vram(0x1000, 0x1000)?;
        let pde0 = self.alloc_vram(0x2000, 0x1000)?;
        self.pramin_zero(pde3, 0x1000);
        self.pramin_zero(pde2, 0x1000);
        self.pramin_zero(pde1, 0x1000);
        self.pramin_zero(pde0, 0x2000);
        // VA 0x1_0000_0000: pde3_idx=0, pde2_idx=0, pde1_idx=8.
        self.pramin_write64(pde3, ((pde2 >> 12) << 8) | 2);
        self.pramin_write64(pde2, ((pde1 >> 12) << 8) | 2);
        self.pramin_write64(pde1 + 8 * 8, ((pde0 >> 12) << 8) | 2);
        self.flush_bus();
        Some((pde3, pde0))
    }

    /// Instance-block PDB words + VA limit for a VRAM page directory, in the format
    /// the arch's MMU actually reads (hwtest 16, stock GM107 mmiotrace).
    ///
    /// - Maxwell (`GM107`) MMU v1 GF100: target 0 (VRAM), not volatile, 128 KiB big
    ///   pages (bit 11 CLEAR — `mmu_ctl` leaves the 128 KiB shift), 40-bit VA limit
    ///   `0xff_ffffffff`. This is exactly `mmu_v1::encode_inst_pdb` with a 40-bit VA.
    ///   The stock CUDA channels read `+0x200 = 0x00210000`, `+0x208 = 0xff_ffffffff`.
    /// - Volta GV100 MMU v2: `| 0xc00` (VER2 bit 10 + 64 KiB bit 11), 45-bit limit.
    ///
    /// Returns `(word_200, word_204, limit_lo, limit_hi)`. On Maxwell the subcontext
    /// PDBs at `+0x2a0` are NOT written (callers gate on `is_maxwell`).
    #[inline]
    fn inst_pdb_words(&self, pdb_phys: u64) -> (u32, u32, u32, u32) {
        if self.arch_mode.is_maxwell() {
            (((pdb_phys as u32) & 0xffff_f000), ((pdb_phys >> 32) as u32) & 0xff,
             0xFFFF_FFFF, 0x0000_00ff)
        } else {
            (((pdb_phys as u32) & !0xfff) | 0xc00, (pdb_phys >> 32) as u32,
             0xffff_ffff, 0x0001_ffff)
        }
    }

    /// hwtest 16 follow-up (stock GM107 mmiotrace): one zeroed VRAM page-table
    /// page for the UVM Maxwell tree (`uvm_node.rs`): the root PDE table and its
    /// small PTs live in VRAM like the stock CUDA directory at 0x210000, so the
    /// instance-block PDB gets aperture 0 and `note_pt_walk` reads the walk through
    /// PRAMIN. The bump allocator never frees, same as `uvm_create_vas`.
    #[inline(never)]
    pub fn uvm_tree_alloc_page(&mut self, bytes: u64) -> Option<u64> {
        let page = self.alloc_vram(bytes, 0x1000)?;
        self.pramin_zero(page, bytes);
        self.flush_bus();
        Some(page)
    }

    /// Hands back one UVM Maxwell tree page of the VA space whose root is `root`. It stays
    /// held until no bound channel uses that root (`release_held_vram`); if the table of
    /// holes cannot grow, the page stays allocated as before.
    pub fn uvm_tree_free_page(&mut self, root: u64, phys: u64, bytes: u64) {
        let hole = VramHole {
            addr: phys,
            bytes,
            root,
        };
        for slot in self.vram_holes.iter_mut() {
            if slot.bytes == 0 {
                *slot = hole;
                return;
            }
        }
        let _ = self.vram_holes.push(hole);
    }

    /// After a VA space's tree pages were handed back: free them now if no bound channel
    /// uses its root, else at a later `alloc_vram` that finds no free block.
    pub fn uvm_tree_release(&mut self) {
        let _ = self.release_held_vram();
    }

    /// hwtest 16 follow-up: write one page-table word of the UVM Maxwell tree
    /// (a GF100 dual PDE entry or a v1 PTE) into its VRAM page. The bus flush keeps
    /// the window writes ordered like `uvm_map_range` does.
    #[inline]
    pub fn uvm_tree_write64(&mut self, phys: u64, val: u64) {
        self.pramin_write64(phys, val);
        self.flush_bus();
    }

    /// Maps a contiguous 4 KiB-aligned sysmem or VRAM range into a UVM VA space
    /// (MMU v1 2-level on Maxwell, MMU v2 5-level on Pascal/Volta) and invalidates the MMU TLB.
    #[inline(never)]
    pub fn uvm_map_range(
        &mut self,
        pde3: u64,
        pde0: u64,
        va_base: u64,
        phys_base: u64,
        bytes: u64,
        is_video: bool,
    ) -> Option<()> {
        if !self.active || self.pci.is_null() || pde3 == 0 || pde0 == 0 || bytes == 0 {
            return None;
        }
        if self.arch_mode.is_maxwell() {
            // Big-page shift from hardware `0x100c80` bit 0 (hwtest 4: the die runs 128
            // KiB big pages, so the MMU reads PDE index `va>>27`, not the hardcoded
            // `va>>26`). The small PT is sized from the same shift.
            //
            // hwtest 16 task 2: the GPFIFO/USERD PTEs written here use the GF100 /
            // Maxwell-1 8-byte layout (`mmu_v1::encode_pte` = `_nv040780rm`
            // `gmmuFmtInitPte_GM10X`), NOT the Volta VER2 layout the non-Maxwell
            // branch below uses (`pte_flags = 0x01/0x0d`). The CUDA channel's GPFIFO
            // is mapped through this branch (`channel_allocate` → `uvm_hw_map_range`);
            // the USERD is sysmem reached via the RAMFC aperture, so it has no PTE.
            let big_page_shift = self.maxwell_big_page_shift();
            let pt_bytes = mmu_v1::small_pt_bytes(big_page_shift);
            let total_pages = bytes.div_ceil(0x1000);
            for p in 0..total_pages {
                let va = va_base + p * 0x1000;
                let walk = mmu_v1::walk_va(va, big_page_shift).ok()?;
                let pde_addr = pde3 + u64::from(walk.pde_index) * 8;
                let raw_pde = u64::from(self.pramin_read32(pde_addr))
                    | (u64::from(self.pramin_read32(pde_addr + 4)) << 32);
                let dec = mmu_v1::decode_pde_multi(raw_pde);
                let pt_small = if dec.aperture_small == mmu_v1::PdeAperture::VideoMemory
                    && dec.addr_small != 0
                {
                    dec.addr_small
                } else {
                    // One small PT per PDE: a 4 KiB PTE for every page of the PDE's
                    // span = `1 << (shift + 1)` bytes (256 KiB at 128 KiB big pages,
                    // 128 KiB at 64 KiB).
                    let pt = self.alloc_vram(pt_bytes, 0x1000)?;
                    self.pramin_zero(pt, pt_bytes);
                    let mut next = dec;
                    next.aperture_small = mmu_v1::PdeAperture::VideoMemory;
                    next.addr_small = pt;
                    next.vol_small = false;
                    self.pramin_write64(pde_addr, mmu_v1::encode_pde_multi(next));
                    pt
                };
                let pte = mmu_v1::encode_pte(mmu_v1::PteParams {
                    valid: true,
                    privilege: false,
                    read_only: false,
                    encrypted: false,
                    phys_addr: phys_base + p * 0x1000,
                    peer_id: 0,
                    volatile: !is_video,
                    aperture: if is_video {
                        mmu_v1::PteAperture::VideoMemory
                    } else {
                        mmu_v1::PteAperture::SysMemCoh
                    },
                    lock: false,
                    kind: mmu_v1::NV_MMU_PTE_KIND_PITCH,
                    comptagline: 0,
                    read_disable: false,
                    write_disable: false,
                });
                self.pramin_write64(pt_small + u64::from(walk.small_pte_index) * 8, pte);
            }
            self.flush_bus();
            self.flush_tlb(pde3);
            return Some(());
        }
        // PTE flags: VALID=1, VID=0<<1 or SYS_COH=2<<1, VOL=1<<3 for sysmem.
        let pte_flags: u64 = if is_video { 0x01 } else { 0x0d };
        let total_pages = bytes.div_ceil(0x1000);
        let mut mapped = 0u64;
        while mapped < total_pages {
            let va = va_base + mapped * 0x1000;
            let slot = (va >> 21) & 0xff;
            let pte_start = (va >> 12) & 0x1ff;
            let chunk = (512 - pte_start).min(total_pages - mapped);
            let pde0_entry_addr = pde0 + slot * 16 + 8;
            let existing = u64::from(self.pramin_read32(pde0_entry_addr))
                | (u64::from(self.pramin_read32(pde0_entry_addr + 4)) << 32);
            let pte4k = if (existing & 0x3) == 2 {
                (existing >> 8) << 12
            } else {
                let page = self.alloc_vram(0x1000, 0x1000)?;
                self.pramin_zero(page, 0x1000);
                self.pramin_write64(pde0_entry_addr, ((page >> 12) << 8) | 2);
                page
            };
            for i in 0..chunk {
                let phys = phys_base + (mapped + i) * 0x1000;
                self.pramin_write64(pte4k + (pte_start + i) * 8, ((phys >> 12) << 8) | pte_flags);
            }
            mapped += chunk;
        }
        self.flush_bus();
        self.flush_tlb(pde3);
        Some(())
    }

    /// Maps an arbitrary list of 4 KiB sysmem physical page addresses (`page_phys`)
    /// into a UVM VA space's `pde0` and invalidates the GV100 MMU TLB for `pde3`.
    #[inline(never)]
    pub fn uvm_map_pages(
        &mut self,
        pde3: u64,
        pde0: u64,
        va_base: u64,
        page_phys: &[u64],
    ) -> Option<()> {
        if !self.active || self.pci.is_null() || pde3 == 0 || pde0 == 0 || page_phys.is_empty() {
            return None;
        }
        // PTE flags: VALID=1 | SYS_COH=2<<1 | VOL=1<<3 = 0x0d.
        let pte_flags: u64 = 0x0d;
        let total_pages = page_phys.len() as u64;
        let mut mapped = 0u64;
        while mapped < total_pages {
            let va = va_base + mapped * 0x1000;
            let slot = (va >> 21) & 0xff;
            let pte_start = (va >> 12) & 0x1ff;
            let chunk = (512 - pte_start).min(total_pages - mapped);
            let pde0_entry_addr = pde0 + slot * 16 + 8;
            let existing = u64::from(self.pramin_read32(pde0_entry_addr))
                | (u64::from(self.pramin_read32(pde0_entry_addr + 4)) << 32);
            let pte4k = if (existing & 0x3) == 2 {
                (existing >> 8) << 12
            } else {
                let page = self.alloc_vram(0x1000, 0x1000)?;
                self.pramin_zero(page, 0x1000);
                self.pramin_write64(pde0_entry_addr, ((page >> 12) << 8) | 2);
                page
            };
            for i in 0..chunk {
                let phys = page_phys[(mapped + i) as usize];
                self.pramin_write64(pte4k + (pte_start + i) * 8, ((phys >> 12) << 8) | pte_flags);
            }
            mapped += chunk;
        }
        self.flush_bus();
        self.flush_tlb(pde3);
        Some(())
    }

    /// Lazily allocates the GV100 MMU v2 `PDE3` root page directory for the RM-managed
    /// default VA space (used by `libnvcuvid.so.1` / `libnvidia-encode.so.1` channels).
    #[inline(never)]
    pub fn ensure_rm_default_pdb(&mut self) -> Option<u64> {
        if !self.active || self.pci.is_null() {
            return None;
        }
        if self.rm_default_pdb == 0 {
            let pde3 = self.alloc_vram(0x1000, 0x1000)?;
            self.pramin_zero(pde3, 0x1000);
            self.flush_bus();
            self.rm_default_pdb = pde3;
        }
        Some(self.rm_default_pdb)
    }

    /// Walks (allocating intermediate tables in VRAM as needed) the 5-level GV100 MMU v2
    /// page table from `pde3` to the 4 KiB PTE table covering `va`.
    #[inline(never)]
    fn walk_or_alloc_v2_pte4k(&mut self, pde3: u64, va: u64) -> Option<u64> {
        let mut read_or_alloc = |entry_addr: u64, bytes: u64| -> Option<u64> {
            let existing = u64::from(self.pramin_read32(entry_addr))
                | (u64::from(self.pramin_read32(entry_addr + 4)) << 32);
            if (existing & 0x3) == 2 {
                Some((existing >> 8) << 12)
            } else {
                let page = self.alloc_vram(bytes, 0x1000)?;
                self.pramin_zero(page, bytes);
                self.pramin_write64(entry_addr, ((page >> 12) << 8) | 2);
                Some(page)
            }
        };
        let i3 = (va >> 47) & 0x3;
        let pde2 = read_or_alloc(pde3 + i3 * 8, 0x1000)?;
        let i2 = (va >> 38) & 0x1ff;
        let pde1 = read_or_alloc(pde2 + i2 * 8, 0x1000)?;
        let i1 = (va >> 29) & 0x1ff;
        let pde0 = read_or_alloc(pde1 + i1 * 8, 0x2000)?;
        let i0 = (va >> 21) & 0xff;
        read_or_alloc(pde0 + i0 * 16 + 8, 0x1000)
    }

    /// Maps `page_count` 4 KiB sysmem pages of `os_token` at `va_base` in the RM-managed
    /// default VA space and invalidates the MMU TLB.
    #[inline(never)]
    pub fn map_rm_default_sysmem(
        &mut self,
        va_base: u64,
        os_token: u64,
        start_page: u64,
        page_count: u64,
    ) -> Option<()> {
        let pde3 = self.ensure_rm_default_pdb()?;
        if page_count == 0 {
            return Some(());
        }
        let mut idx = 0u64;
        while idx < page_count {
            let va = va_base + idx * 0x1000;
            let pte4k = self.walk_or_alloc_v2_pte4k(pde3, va)?;
            let pte_start = (va >> 12) & 0x1ff;
            let chunk = (512 - pte_start).min(page_count - idx);
            for i in 0..chunk {
                let mut phys = 0u64;
                if unsafe {
                    nv_rs_rmapi_os_page_dma(self.gpu_id, os_token, start_page + idx + i, &mut phys)
                } != 0
                {
                    return None;
                }
                self.pramin_write64(pte4k + (pte_start + i) * 8, ((phys >> 12) << 8) | 0x0d);
            }
            idx += chunk;
        }
        self.flush_bus();
        self.flush_tlb(pde3);
        Some(())
    }

    /// Maps a contiguous VRAM range `[vram_phys, vram_phys + size)` at `va_base` in the
    /// RM-managed default VA space and invalidates the MMU TLB.
    #[inline(never)]
    pub fn map_rm_default_vram(
        &mut self,
        va_base: u64,
        vram_phys: u64,
        size: u64,
        pte_kind: u8,
    ) -> Option<()> {
        let pde3 = self.ensure_rm_default_pdb()?;
        let page_count = size.div_ceil(0x1000);
        if page_count == 0 {
            return Some(());
        }
        let kind_bits = (u64::from(pte_kind) & 0xff) << 56;
        let mut idx = 0u64;
        while idx < page_count {
            let va = va_base + idx * 0x1000;
            let pte4k = self.walk_or_alloc_v2_pte4k(pde3, va)?;
            let pte_start = (va >> 12) & 0x1ff;
            let chunk = (512 - pte_start).min(page_count - idx);
            for i in 0..chunk {
                let phys = vram_phys + (idx + i) * 0x1000;
                self.pramin_write64(
                    pte4k + (pte_start + i) * 8,
                    kind_bits | ((phys >> 12) << 8) | 0x01,
                );
            }
            idx += chunk;
        }
        self.flush_bus();
        self.flush_tlb(pde3);
        Some(())
    }

    /// Allocates and programs a live GV100 CE GPFIFO channel instance block + CCSR bind/enable.
    #[inline(never)]
    pub fn uvm_bind_ce_channel(
        &mut self,
        hw_chid: u32,
        pde3: u64,
        gpfifo_va: u64,
        gpfifo_entries: u32,
        userd_phys: u64,
    ) -> Option<u64> {
        if !self.active || self.pci.is_null() || pde3 == 0 || !gpfifo_entries.is_power_of_two() {
            return None;
        }
        let inst = self.alloc_vram(0x1000, 0x1000)?;
        let mb = self.alloc_vram(0x1000, 0x1000)?;
        self.pramin_zero(inst, 0x1000);
        self.pramin_zero(mb, 0x1000);

        let (pdb_lo, pdb_hi, limit_lo, limit_hi) = self.inst_pdb_words(pde3);
        self.pramin_write32(inst + 0x200, pdb_lo);
        self.pramin_write32(inst + 0x204, pdb_hi);
        self.pramin_write32(inst + 0x208, limit_lo);
        self.pramin_write32(inst + 0x20c, limit_hi);

        // Subcontext PDBs (+0x298 mask, +0x2a0 table) are a Volta GV100 MMU v2
        // feature. Maxwell (GM107) MMU v1 has no subcontext PDBs — the stock driver
        // writes nothing there (hwtest 16 trace).
        if !self.arch_mode.is_maxwell() {
            // Subcontext 0 valid with PDB.
            self.pramin_write32(inst + 0x298, 0x1);
            self.pramin_write32(inst + 0x29c, 0x0);
            self.pramin_write32(inst + 0x2a0, pdb_lo);
            self.pramin_write32(inst + 0x2a4, pdb_hi);
            for sc in 1..64u64 {
                let off = 0x2a0 + sc * 16;
                self.pramin_write32(inst + off, 1);
                self.pramin_write32(inst + off + 4, 1);
            }
        }

        // RAMFC words matching `fifo::initialize_ramfc` + `fifo::userd_words` bit-for-bit.
        let userd_lo = (userd_phys as u32) | 2; // Aperture::SystemCoherent = 2
        let userd_hi = ((userd_phys >> 32) as u32) & 0xff;
        self.pramin_write32(inst + 0x08, userd_lo);
        self.pramin_write32(inst + 0x0c, userd_hi);
        self.pramin_write32(inst + 0x10, 0xface);
        // hwtest 16 (stock GM107 mmiotrace): the stock driver writes RAMFC +0x30 =
        // 0x7ffff902 — the ACQUIRE word's DISABLED case (`fifo::acquire_word`), NOT
        // nouveau's `0xfffff902` (hwtest 14's guess, which the trace disproves). The
        // stock RAMFC matches ours on every other word; the only remaining diff was
        // +0x9c (now set below).
        self.pramin_write32(inst + 0x30, 0x7fff_f902);
        self.pramin_write32(inst + 0x48, gpfifo_va as u32);
        self.pramin_write32(
            inst + 0x4c,
            (((gpfifo_va >> 32) as u32) & 0xff) | (gpfifo_entries.trailing_zeros() << 16),
        );
        self.pramin_write32(inst + 0x84, 0x2040_0000);
        self.pramin_write32(inst + 0x94, 0x3000_0001);
        self.pramin_write32(inst + 0x9c, 0x0000_0100);
        // hwtest 16 (stock GM107 mmiotrace): the stock driver writes NOTHING at
        // +0xac, +0xb8 or +0xfc. Those three were the PB-timeslice plumbing hwtest 14
        // added from nouveau's PFIFO_FIXED_CTX path; the trace disproves it, so they
        // stay 0 (the pramin_zero above already cleared them).
        // UVM channels are privileged (CE physical vidmem writes + MEM_OP TLB invalidates):
        // RAMFC 0xe4 = 0x20 (HCE_CTRL_PRIV) and 0xf4 = 0x1120 (bit 8 = flag_3f9 / PRIV).
        // hwtest 14: `0xe4 = 0x20` is our own privileged flag (`fifo::initialize_ramfc` writes
        // it as `if p.privileged { 0x20 }`), not a nouveau word.
        self.pramin_write32(inst + 0xe4, 0x20);
        self.pramin_write32(inst + 0xe8, hw_chid);
        self.pramin_write32(inst + 0xf4, 0x1120);
        self.pramin_write32(inst + 0xf8, 0x1000_3080);
        self.pramin_write32(inst + 0x218, 0);
        self.pramin_write32(inst + 0x220, mb as u32);
        self.pramin_write32(inst + 0x224, (mb >> 32) as u32);
        self.flush_bus();

        let bind_word = nv_rs_core::fifo::ccsr_binding(inst, Aperture::Video).ok()?;
        let gpu_id = self.gpu_id;
        let _ = self.bind(gpu_id, hw_chid, bind_word);
        let _ = self.enable(gpu_id, hw_chid);
        // hwtest 8 order check against the stock RM trace (`bind` -> `enable_set` -> TLB
        // invalidate -> runlist submit): this path bound and enabled but never invalidated the
        // TLB, so PFIFO could parse the runlist against stale TLB entries for the new PDB.
        self.flush_tlb(pde3);
        Some(inst)
    }

    /// Submits a GV100 CE runlist containing all active UVM channels on `runlist`,
    /// and caches them so subsequent RM user runlist rebuilds preserve them.
    #[inline(never)]
    pub fn uvm_submit_ce_runlist(&mut self, runlist: u32, entries: &[(u16, u16, u64, u64)]) {
        if !self.active || self.pci.is_null() || (runlist as usize) >= MAX_RUNLISTS {
            return;
        }
        let rl = runlist as usize;
        self.uvm_rl_entries[rl].clear_and_free();
        for &src in entries.iter() {
            let _ = self.uvm_rl_entries[rl].push(src);
        }
        let gpu_id = self.gpu_id;
        if self.runlist_begin(gpu_id, runlist) != status::OK {
            return;
        }
        let _ = self.runlist_submit(gpu_id, runlist);
        // hwtest 8: RM writes GP_PUT in the channel's USERD page and rings the usermode doorbell
        // (`0x810090`) around this call, so this is the closest in-driver point to "after the
        // kick".
        self.note_bringup(NOTE_CCSR_POST_KICK, self.rd32(CCSR_CH2_STATUS));
    }

    /// Phase 1 of `_nv028267rm` UVM CE channel teardown: disable channel, preempt TSG, bus flush.
    #[inline(never)]
    pub fn uvm_disable_preempt_ce_channel(&mut self, hw_tsg_id: u32, hw_chid: u32) {
        if !self.active || self.pci.is_null() {
            return;
        }
        let gpu_id = self.gpu_id;
        let _ = self.disable(gpu_id, hw_chid);
        let _ = self.preempt_group(gpu_id, hw_tsg_id, true, None);
        self.flush_bus();
    }

    /// Phase 2 of `_nv028267rm` UVM CE channel teardown (after runlist removal): flush runlist,
    /// snapshot channel status, unbind CCSR, and flush bus.
    #[inline(never)]
    pub fn uvm_finish_unbind_ce_channel(&mut self, hw_chid: u32) {
        if !self.active || self.pci.is_null() {
            return;
        }
        let gpu_id = self.gpu_id;
        self.runlist_flush(gpu_id);
        let _ = self.channel_status(gpu_id, hw_chid);
        let _ = self.unbind(gpu_id, hw_chid);
        self.flush_bus();
    }

    /// Migrates a UVM VA space's top-level PDE3 to UVM's externally allocated page directory
    /// (`nvUvmInterfaceSetPageDirectory`): copies RM's `old_pde3[0]` (`0..128 TB`) into
    /// `new_pde3[0]`, updates the PDB + subcontext 0 in every channel instance block, and
    /// invalidates the GV100 MMU TLB.
    #[inline(never)]
    pub fn uvm_set_page_directory(
        &mut self,
        old_pde3: u64,
        new_pde3: u64,
        vidmem: bool,
        channel_insts: &[u64],
    ) {
        if !self.active || self.pci.is_null() || old_pde3 == 0 || new_pde3 == 0 {
            return;
        }
        if vidmem {
            let rm_pde3_0_lo = self.pramin_read32(old_pde3);
            let rm_pde3_0_hi = self.pramin_read32(old_pde3 + 4);
            self.pramin_write32(new_pde3, rm_pde3_0_lo);
            self.pramin_write32(new_pde3 + 4, rm_pde3_0_hi);
        }
        let aperture_bits: u32 = if vidmem { 0x0 } else { 0x2 };
        // Maxwell (GM107) MMU v1: the page directory is a VRAM GF100 PDB word (target
        // 0, no VER2/64K bits). Volta GV100 keeps the `| 0xc00 | aperture` V2 root.
        let (pdb_lo, pdb_hi) =
            if self.arch_mode.is_maxwell() {
                (((new_pde3 as u32) & 0xffff_f000), ((new_pde3 >> 32) as u32) & 0xff)
            } else {
                (((new_pde3 as u32) & !0xfff) | 0xc00 | aperture_bits,
                 (new_pde3 >> 32) as u32)
            };
        for &inst in channel_insts {
            if inst != 0 {
                self.pramin_write32(inst + 0x200, pdb_lo);
                self.pramin_write32(inst + 0x204, pdb_hi);
                // Subcontext PDBs are Volta-only; Maxwell writes nothing at +0x2a0.
                if !self.arch_mode.is_maxwell() {
                    self.pramin_write32(inst + 0x2a0, pdb_lo);
                    self.pramin_write32(inst + 0x2a4, pdb_hi);
                }
            }
        }
        self.flush_bus();
        self.flush_tlb(old_pde3);
        if vidmem {
            self.flush_tlb(new_pde3);
        }
    }

    /// Maps the 3 global GR circular buffers (`BUNDLE_CB`, `PAGEPOOL`, `ATTRIBUTE_CB`)
    /// referenced by the saved golden context image into a stock-UVM-owned VRAM V2 page
    /// directory (`pde3`), walking existing PDEs via PRAMIN without clobbering any
    /// UVM-created entries, then flushes the bus and invalidates the GV100 MMU TLB.
    #[inline(never)]
    pub fn uvm_map_global_ctx_in_pde3(&mut self, pde3: u64) {
        use nv_rs_core::uvm::mmu_v2;
        use nv_rs_core::uvm::va_space::Protection;

        if !self.active || self.pci.is_null() || pde3 == 0 {
            return;
        }
        let globals = self.global_ctx_buffers_phys();
        for &(va_base, phys_base, size) in &globals {
            if va_base == 0 || phys_base == 0 || size == 0 {
                continue;
            }
            let pages = size / mmu_v2::PAGE_4K;
            for p in 0..pages {
                let va = va_base + p * mmu_v2::PAGE_4K;
                let phys = phys_base + p * mmu_v2::PAGE_4K;
                let (i3, i2, i1, i0, ip) = mmu_v2::va_indices_4k(va);

                let e3_addr = pde3 + u64::from(i3) * 8;
                let e3 = u64::from(self.pramin_read32(e3_addr))
                    | (u64::from(self.pramin_read32(e3_addr + 4)) << 32);
                let pde2 = if (e3 & 0x6) == 0 {
                    let Some(pg) = self.alloc_vram(0x1000, 0x1000) else {
                        return;
                    };
                    self.pramin_zero(pg, 0x1000);
                    self.pramin_write64(e3_addr, mmu_v2::make_single_pde(pg, true));
                    pg
                } else {
                    ((e3 >> 8) & 0x01ff_ffff) << 12
                };

                let e2_addr = pde2 + u64::from(i2) * 8;
                let e2 = u64::from(self.pramin_read32(e2_addr))
                    | (u64::from(self.pramin_read32(e2_addr + 4)) << 32);
                let pde1 = if (e2 & 0x6) == 0 {
                    let Some(pg) = self.alloc_vram(0x1000, 0x1000) else {
                        return;
                    };
                    self.pramin_zero(pg, 0x1000);
                    self.pramin_write64(e2_addr, mmu_v2::make_single_pde(pg, true));
                    pg
                } else {
                    ((e2 >> 8) & 0x01ff_ffff) << 12
                };

                let e1_addr = pde1 + u64::from(i1) * 8;
                let e1 = u64::from(self.pramin_read32(e1_addr))
                    | (u64::from(self.pramin_read32(e1_addr + 4)) << 32);
                let pde0 = if (e1 & 0x6) == 0 {
                    let Some(pg) = self.alloc_vram(0x1000, 0x1000) else {
                        return;
                    };
                    self.pramin_zero(pg, 0x1000);
                    self.pramin_write64(e1_addr, mmu_v2::make_single_pde(pg, true));
                    pg
                } else {
                    ((e1 >> 8) & 0x01ff_ffff) << 12
                };

                let e0_small_addr = pde0 + u64::from(i0) * 16 + 8;
                let e0 = u64::from(self.pramin_read32(e0_small_addr))
                    | (u64::from(self.pramin_read32(e0_small_addr + 4)) << 32);
                let pt = if (e0 & 0x6) == 0 {
                    let Some(pg) = self.alloc_vram(0x1000, 0x1000) else {
                        return;
                    };
                    self.pramin_zero(pg, 0x1000);
                    self.pramin_write64(e0_small_addr, mmu_v2::make_dual_pde_small(pg, true));
                    pg
                } else {
                    ((e0 >> 8) & 0x01ff_ffff) << 12
                };

                let pte = mmu_v2::make_pte_4k(phys, true, Protection::ReadWriteAtomic, true);
                self.pramin_write64(pt + u64::from(ip) * 8, pte);
            }
        }
        self.flush_bus();
        self.flush_tlb(pde3);
    }

    /// Builds a real 5-level GV100 V2 page directory in VRAM mapping `ctx_vram`
    /// and the global GR circular buffers (`BUNDLE_CB`, `PAGEPOOL`, `ATTRIBUTE_CB`),
    /// commits the PDB + subcontext table + `NV_RAMIN_ENGINE_WFI_PTR` (`MODE_VIRTUAL = 4`)
    /// + `RAMFC + 0xac = 0x3_0000` into `scratch_inst`, and invalidates the MMU TLB.
    fn setup_golden_instance_block(
        &mut self,
        scratch_inst: u64,
        ctx_vram: u64,
        ctx_size: u64,
    ) -> Option<nv_rs_core::gpu::gr_golden::GlobalCtxBuffers> {
        let pde3 = self.alloc_vram(0x1000, 0x1000)?;
        let pde2 = self.alloc_vram(0x1000, 0x1000)?;
        let pde1 = self.alloc_vram(0x1000, 0x1000)?;
        let pde0 = self.alloc_vram(0x2000, 0x1000)?;
        self.pramin_zero(pde3, 0x1000);
        self.pramin_zero(pde2, 0x1000);
        self.pramin_zero(pde1, 0x1000);
        self.pramin_zero(pde0, 0x2000);

        let pde3_idx = (GOLDEN_CTX_VA >> 47) & 0x3;
        let pde2_idx = (GOLDEN_CTX_VA >> 38) & 0x1ff;
        let pde1_idx = (GOLDEN_CTX_VA >> 29) & 0x1ff;

        // V2 PDE entry in VID_MEM: ((child_phys >> 12) << 8) | 2 (matches bar1_setup.rs).
        self.pramin_write64(pde3 + pde3_idx * 8, ((pde2 >> 12) << 8) | 2);
        self.pramin_write64(pde2 + pde2_idx * 8, ((pde1 >> 12) << 8) | 2);
        self.pramin_write64(pde1 + pde1_idx * 8, ((pde0 >> 12) << 8) | 2);

        // Allocate VRAM for BUNDLE_CB (12 KiB), PAGEPOOL (128 KiB), ATTRIBUTE_CB (~9.5 MiB).
        let bundle_phys = self.alloc_vram(u64::from(GOLDEN_BUNDLE_CB_SIZE), 0x1000)?;
        self.pramin_zero(bundle_phys, u64::from(GOLDEN_BUNDLE_CB_SIZE));
        let pagepool_phys = self.alloc_vram(GOLDEN_PAGEPOOL_SIZE, 0x1000)?;
        self.pramin_zero(pagepool_phys, GOLDEN_PAGEPOOL_SIZE);
        let attrib_bytes = u64::from(GOLDEN_ATTRIB_CB_SIZE).div_ceil(0x1000) * 0x1000;
        let attrib_phys = self.alloc_vram(attrib_bytes, 0x1000)?;
        self.bundle_cb_phys = bundle_phys;
        self.pagepool_phys = pagepool_phys;
        self.attrib_cb_phys = attrib_phys;

        self.map_v2_range_in_pde0(pde0, GOLDEN_CTX_VA, ctx_vram, ctx_size)?;
        self.map_v2_range_in_pde0(
            pde0,
            GOLDEN_BUNDLE_CB_VA,
            bundle_phys,
            u64::from(GOLDEN_BUNDLE_CB_SIZE),
        )?;
        self.map_v2_range_in_pde0(
            pde0,
            GOLDEN_PAGEPOOL_VA,
            pagepool_phys,
            GOLDEN_PAGEPOOL_SIZE,
        )?;
        self.map_v2_range_in_pde0(pde0, GOLDEN_ATTRIB_CB_VA, attrib_phys, attrib_bytes)?;

        // Instance block (`_nv040832rm` + `_nv019334rm` / `_nv027693rm`).
        let (pdb_lo, pdb_hi, limit_lo, limit_hi) = self.inst_pdb_words(pde3);
        self.pramin_write32(scratch_inst + 0x200, pdb_lo);
        self.pramin_write32(scratch_inst + 0x204, pdb_hi);
        self.pramin_write32(scratch_inst + 0x208, limit_lo);
        self.pramin_write32(scratch_inst + 0x20c, limit_hi);

        let wfi_lo = ((GOLDEN_CTX_VA as u32) & !0xfff) | 0x4;
        let wfi_hi = ((GOLDEN_CTX_VA >> 32) as u32) & 0xff;
        self.pramin_write32(scratch_inst + 0x210, wfi_lo);
        self.pramin_write32(scratch_inst + 0x214, wfi_hi);

        // Subcontext PDBs are a Volta GV100 MMU v2 feature; Maxwell (GM107) MMU v1
        // writes nothing at +0x298..+0x2a0.
        if !self.arch_mode.is_maxwell() {
            self.pramin_write32(scratch_inst + 0x298, 0x3);
            self.pramin_write32(scratch_inst + 0x29c, 0);
            for sc in 0..64u64 {
                let off = 0x2a0 + sc * 16;
                if sc < 2 {
                    self.pramin_write32(scratch_inst + off, pdb_lo);
                    self.pramin_write32(scratch_inst + off + 4, pdb_hi);
                } else {
                    self.pramin_write32(scratch_inst + off, 1);
                    self.pramin_write32(scratch_inst + off + 4, 1);
                }
            }
        }
        self.pramin_write32(scratch_inst + 0xac, 0x3_0000);
        self.flush_bus();

        // Invalidate MMU TLB for this PDB (`bar1_setup.rs` INVALIDATE_ENTRIES = 0x8000_00c5).
        self.wr32(MMU_INVALIDATE_PDB_REG, ((pde3 >> 12) as u32) << 4);
        self.wr32(MMU_INVALIDATE_UPPER_REG, 0);
        self.wr32(MMU_INVALIDATE_REG, 0x8000_00c5);
        for _ in 0..10_000 {
            if self.rd32(MMU_INVALIDATE_REG) & 0x8000_0000 == 0 {
                break;
            }
        }
        self.flush_bus();
        Some(nv_rs_core::gpu::gr_golden::GlobalCtxBuffers {
            bundle_cb_va: GOLDEN_BUNDLE_CB_VA,
            bundle_cb_size: GOLDEN_BUNDLE_CB_SIZE,
            pagepool_va: GOLDEN_PAGEPOOL_VA,
            attrib_cb_va: GOLDEN_ATTRIB_CB_VA,
            attrib_cb_size: GOLDEN_ATTRIB_CB_SIZE,
        })
    }

    fn flush_bus(&self) {
        self.wr32(BUS_FLUSH_REG, 1);
        for _ in 0..10_000 {
            if self.rd32(BUS_FLUSH_REG) & 1 == 0 {
                break;
            }
        }
    }

    /// W1C-clears any pending PBDMA (`0x40108`/`0x40148`), PFIFO (`0x2100`), and HUB
    /// MMU fault (`0x100e60`/`0x259c`) interrupt bits so subsequent runlists and unload
    /// see a clean PFIFO state.
    #[inline(never)]
    fn clear_pfifo_pbdma_intrs(&self) {
        if self.pci.is_null() {
            return;
        }
        for p in 0..14u64 {
            let i0 = self.rd32(0x4_0108 + p * 0x2000);
            if i0 != 0 {
                self.wr32(0x4_0108 + p * 0x2000, i0);
            }
            let i1 = self.rd32(0x4_0148 + p * 0x2000);
            if i1 != 0 {
                self.wr32(0x4_0148 + p * 0x2000, i1);
            }
        }
        let intr = self.rd32(0x2100);
        if intr != 0 {
            self.wr32(0x2100, intr);
        }
        // `0x100e60` is the GV100 HUB MMU fault status; it does not exist on GM10x, where
        // touching it raises a PRI timeout (ringmaster 0x120058 bit 8, error 0xbadf1100 at
        // 0x122120) that is never acknowledged (claude hwtest 27b).
        let fstat = if self.arch_mode.is_maxwell() { 0 } else { self.rd32(0x10_0e60) };
        if fstat != 0 {
            self.wr32(0x10_0e60, 0x8000_0000);
        }
        let fid = self.rd32(0x259c);
        if fid != 0 {
            self.wr32(0x259c, fid);
        }
        self.flush_bus();
    }

    /// Activates the live engine for `gpu_id` with a live PCI lease, FECS context sizes,
    /// and netlist golden-context regions. Populates `gr_ctx_vram` with a FECS-saved
    /// golden GR context image before exposing the GPU to userspace.
    #[allow(clippy::too_many_arguments)]
    #[inline(never)]
    pub fn activate(
        &mut self,
        gpu_id: u32,
        pci: *mut c_void,
        main_ctx_size: u64,
        bar1_base: u64,
        vram_usable: u64,
        golden: &nv_rs_core::gpu::gr_golden::GoldenRegions<'_>,
        runlists: &dyn RunlistOwner,
    ) {
        self.gpu_id = gpu_id;
        self.pci = pci;
        self.arch_mode = EngineArchMode::VoltaGv100;
        let mut hw_pce_key = 0u64;
        for i in 0..9u64 {
            hw_pce_key |= u64::from(self.rd32(0x10_4040 + i * 4) & 0xf) << (i * 4);
        }
        self.ce_pce2lce_key = hw_pce_key;
        self.reset_mig_and_pmu_defaults(false);
        self.bar1_identity_base = bar1_base;
        let (vram_cursor, vram_floor, _) = gv100_vram_window(vram_usable);
        self.vram_cursor = vram_cursor;
        self.vram_floor = vram_floor;
        self.disarm_pgraph_irq();
        self.used_runlists = 0;
        self.tracked_tsgs.clear_and_free();
        self.tracked_channels.clear_and_free();
        self.vram_holes.clear_and_free();
        for slot in self.p2p_peers.iter_mut() {
            unsafe { core::ptr::write_volatile(slot, P2pPeerSlot::empty()) };
        }
        let num_ch = self.rd32(0x2008);
        self.num_channels = if num_ch != 0 && num_ch != u32::MAX {
            num_ch
        } else {
            0x1000
        };
        if let Some(dummy) = self.alloc_vram(0x1000, 0x1000) {
            self.pramin_zero(dummy, 0x1000);
            self.dummy_page = dummy;
        }
        for rl in 0..MAX_RUNLISTS {
            for b in 0..2 {
                if let Some(addr) = self.alloc_vram(RUNLIST_BYTES, 0x1000) {
                    self.runlist_bufs[rl][b] = addr;
                }
            }
            self.runlist_flip[rl] = 0;
        }
        let main_sz = if main_ctx_size != 0 {
            main_ctx_size
        } else {
            0x18_0000
        };
        self.gr_ctx_sizes[0] = ContextBuffer {
            size: main_sz,
            alignment: 0x1000,
        };
        self.gr_ctx_sizes[1] = ContextBuffer {
            size: 0x1000,
            alignment: 0x1000,
        };
        self.gr_ctx_count = 2;
        let mut golden_ok = false;
        if let Some(ctx_vram) = self.alloc_vram(main_sz, 0x1000) {
            self.pramin_zero(ctx_vram, main_sz);
            // `_nv033210rm`: golden header word at +0x1c = 1 before FECS method 0x09.
            self.pramin_write32(ctx_vram + 0x1c, 1);
            self.gr_ctx_vram = ctx_vram;
            if let Some(scratch_inst) = self.alloc_vram(0x1000, 0x1000) {
                self.pramin_zero(scratch_inst, 0x1000);
                if let Some(global_cbs) =
                    self.setup_golden_instance_block(scratch_inst, ctx_vram, main_sz)
                {
                    GOLDEN_SCRATCH_INST.store(scratch_inst, Ordering::Release);
                    let out = nv_rs_core::gpu::gr_golden::create_golden_diag(
                        self,
                        scratch_inst,
                        golden,
                        &global_cbs,
                    );
                    unsafe {
                        nv_rs_bringup_note(pci, NOTE_GOLDEN, out.status.0);
                        nv_rs_bringup_note(pci, NOTE_GOLDEN_STEP, out.step);
                        nv_rs_bringup_note(pci, NOTE_GOLDEN_MB0, out.fecs_mailbox0);
                        nv_rs_bringup_note(pci, NOTE_GOLDEN_STAT, out.gr_status);
                    }
                    golden_ok = out.status == NvStatus::OK;
                }
            }
            self.flush_bus();
        }
        // Fail-closed: only expose live channel scheduling if golden context creation succeeded.
        self.active = golden_ok;
        if self.active {
            self.arm_pgraph_irq();
            self.enable_replayable_fault_buffer();
            self.init_scrub_ce(runlists);
            self.extend_bar1_identity_map(vram_usable);
        }
    }

    /// Extends GV100 BAR1's 1:1 2 MiB huge-page identity map beyond `bar1_bringup`'s initial
    /// `0..2 GiB - 2 MiB` window (`dir_idx 0..=3`) to cover all usable user VRAM (`video_last + 1`),
    /// clamped to the PCI BAR1 aperture (`bar1_aperture - bar1_identity_base`).
    ///
    /// Without this, any `NV01_MEMORY_LOCAL_USER` (`0x40`) CPU BAR1 mapping — notably a second
    /// process's channel `USERD` allocated above 2 GiB VRAM after a large model is resident —
    /// lands on `SPARSE` PDE1 entries (`dir_idx >= 4`), silently dropping `GP_PUT` writes!
    #[inline(never)]
    fn extend_bar1_identity_map(&mut self, vram_usable: u64) {
        self.bar1_ext_pde1 = 0;
        self.bar1_ext_dir_end = 0;
        self.bar1_ext_bytes = 0;
        if !self.active
            || self.pci.is_null()
            || !matches!(self.arch_mode, EngineArchMode::VoltaGv100)
            || self.bar1_identity_base == 0
        {
            return;
        }
        let mut aperture = 0u64;
        if unsafe { nv_rs_pci_bar1_bytes(self.pci, &mut aperture) } != 0 || aperture <= 0x8000_0000
        {
            return;
        }
        // Read BAR1_BLOCK (0x1704): valid bit 31, Video aperture bits 29:28 == 0, addr >> 12 in 27:0.
        let bar1_blk = self.rd32(0x1704);
        if (bar1_blk & 0x8000_0000) == 0 || (bar1_blk & 0x3000_0000) != 0 {
            return;
        }
        let bar1_inst = u64::from(bar1_blk & 0x0fff_ffff) << 12;
        let pdb_lo = self.pramin_read32(bar1_inst + 0x200);
        let pdb_hi = self.pramin_read32(bar1_inst + 0x204);
        if (pdb_lo & 0x3) != 0 {
            return;
        }
        let pde3 = u64::from(pdb_lo & !0xfff) | (u64::from(pdb_hi & 0xff) << 32);
        if pde3 == 0 {
            return;
        }
        let rd64 = |eng: &Self, addr: u64| -> u64 {
            u64::from(eng.pramin_read32(addr)) | (u64::from(eng.pramin_read32(addr + 4)) << 32)
        };
        let pde3_e0 = rd64(self, pde3);
        if (pde3_e0 & 0x6) != 2 {
            return;
        }
        let pde2 = ((pde3_e0 >> 8) & 0x0fff_ffff) << 12;
        let pde2_e0 = rd64(self, pde2);
        if (pde2_e0 & 0x6) != 2 {
            return;
        }
        let pde1 = ((pde2_e0 >> 8) & 0x0fff_ffff) << 12;
        if pde1 == 0 {
            return;
        }

        let (_, _, video_last) = gv100_vram_window(vram_usable);
        let max_phys = aperture.saturating_sub(self.bar1_identity_base) & !0x1f_ffff;
        let target_phys = video_last
            .saturating_add(1)
            .div_ceil(0x20_0000)
            .saturating_mul(0x20_0000)
            .min(max_phys);
        let start_va: u64 = 0x8000_0000; // dir_idx 4 (first 512 MiB PDE0 past bar1_bringup's 0..2 GiB)
        if target_phys + self.bar1_identity_base <= start_va {
            return;
        }
        let end_va = target_phys + self.bar1_identity_base;
        let mut max_dir = 4u32;
        let mut dir_va = start_va;
        while dir_va < end_va {
            let dir_idx = (dir_va >> 29) as u32;
            if dir_idx >= 512 {
                break;
            }
            let Some(pde0) = self.alloc_vram(0x1000, 0x1000) else {
                break;
            };
            self.pramin_zero(pde0, 0x1000);
            for slot in 0..256u64 {
                let va = dir_va + (slot << 21);
                if va >= end_va {
                    break;
                }
                let phys = va - self.bar1_identity_base;
                // 2 MiB huge-page PTE in PDE0 dual entry (low 8B = PTE, high 8B = 0):
                // VALID=1 | VID_MEM(0) | VOL=0 | RO=0 | ATOMIC_DISABLE=0 | KIND=0.
                let pte_lo = ((phys >> 12) << 8) | 0x01;
                self.pramin_write64(pde0 + slot * 16, pte_lo);
                self.pramin_write64(pde0 + slot * 16 + 8, 0);
            }
            let pde1_val = ((pde0 >> 12) << 8) | 0x02; // bar2_setup::directory_pointer(pde0)
            self.pramin_write64(pde1 + u64::from(dir_idx) * 8, pde1_val);
            max_dir = dir_idx + 1;
            dir_va += 1u64 << 29;
        }
        self.bar1_ext_pde1 = pde1;
        self.bar1_ext_dir_end = max_dir;
        // what the installed directories map from VRAM 0 (a failed allocation ends the loop early); none installed:
        // 0, bar1_bringup's window applies
        self.bar1_ext_bytes = if max_dir > 4 {
            (u64::from(max_dir) << 29).min(end_va) - self.bar1_identity_base
        } else {
            0
        };
        self.flush_bus();
        // Invalidate BAR1 MMU TLB (VID_MEM PDB aperture = 0, INVALIDATE_ENTRIES = 0x8000_00c5).
        for _ in 0..10_000 {
            if self.rd32(0x10_0c80) & 0x00ff_0000 != 0 {
                break;
            }
        }
        self.wr32(MMU_INVALIDATE_PDB_REG, ((pde3 >> 12) as u32) << 4);
        self.wr32(MMU_INVALIDATE_UPPER_REG, ((pde3 >> 40) & 0xf_ffff) as u32);
        self.wr32(MMU_INVALIDATE_REG, 0x8000_00c5);
        for _ in 0..10_000 {
            if self.rd32(0x10_0c80) & 0x8000 != 0 {
                break;
            }
        }
        self.flush_bus();
        let mapped_mib = ((u64::from(max_dir) << 29).min(end_va) - self.bar1_identity_base) >> 20;
        unsafe { nv_rs_bringup_note(self.pci, NOTE_BAR1_EXTEND, mapped_mib as u32) };
    }

    /// Restores extended BAR1 PDE1 entries `[4..bar1_ext_dir_end)` back to `SPARSE (8)` before
    /// `bar1_bringup` tears down `bar1_setup::Space`.
    #[inline(never)]
    fn restore_bar1_extended_pde1(&mut self) {
        if self.bar1_ext_pde1 != 0 && self.bar1_ext_dir_end > 4 && !self.pci.is_null() {
            for dir_idx in 4..self.bar1_ext_dir_end {
                self.pramin_write64(self.bar1_ext_pde1 + u64::from(dir_idx) * 8, 8);
            }
            self.flush_bus();
        }
        self.bar1_ext_pde1 = 0;
        self.bar1_ext_dir_end = 0;
        self.bar1_ext_bytes = 0;
    }

    /// Initializes the internal GV100 Copy Engine (`0xC3B5`) channel on CE3 (`SCRUB_RUNLIST = 7`,
    /// reserved top TSG/ChID `0xffe`) with VRAM-resident instance block, page tables, GPFIFO,
    /// pushbuffer, USERD, and completion semaphore. Fail-closed if self-test semaphore times out.
    #[inline(never)]
    fn init_scrub_ce(&mut self, runlists: &dyn RunlistOwner) {
        self.scrub_ce.active = false;
        self.scrub_ce.inst_vram = 0;
        self.scrub_ce.userd_vram = 0;
        self.scrub_ce.gpfifo_vram = 0;
        self.scrub_ce.pb_vram = 0;
        self.scrub_ce.sem_vram = 0;
        self.scrub_ce.gp_put = 0;
        self.scrub_ce.seq = 0;
        if !self.active
            || self.pci.is_null()
            || !matches!(self.arch_mode, EngineArchMode::VoltaGv100)
        {
            return;
        }
        let Some((pde3, pde0)) = self.uvm_create_vas() else {
            unsafe { nv_rs_bringup_note(self.pci, NOTE_SCRUB_CE, 1) };
            return;
        };
        // 3 contiguous 4 KiB pages in VRAM: GPFIFO (0x0000), pushbuffer (0x1000), semaphore (0x2000).
        let Some(ring_vram) = self.alloc_vram(0x3000, 0x1000) else {
            unsafe { nv_rs_bringup_note(self.pci, NOTE_SCRUB_CE, 2) };
            return;
        };
        let Some(userd_vram) = self.alloc_vram(0x1000, 0x1000) else {
            unsafe { nv_rs_bringup_note(self.pci, NOTE_SCRUB_CE, 3) };
            return;
        };
        let Some(inst_vram) = self.alloc_vram(0x1000, 0x1000) else {
            unsafe { nv_rs_bringup_note(self.pci, NOTE_SCRUB_CE, 4) };
            return;
        };
        let Some(mb_vram) = self.alloc_vram(0x1000, 0x1000) else {
            unsafe { nv_rs_bringup_note(self.pci, NOTE_SCRUB_CE, 5) };
            return;
        };
        self.pramin_zero(ring_vram, 0x3000);
        self.pramin_zero(userd_vram, 0x1000);
        self.pramin_zero(inst_vram, 0x1000);
        self.pramin_zero(mb_vram, 0x1000);

        if self
            .map_v2_range_in_pde0(pde0, SCRUB_GPFIFO_VA, ring_vram, 0x3000)
            .is_none()
        {
            unsafe { nv_rs_bringup_note(self.pci, NOTE_SCRUB_CE, 6) };
            return;
        }

        // Program GV100 privileged CE instance block (matching `uvm_bind_ce_channel`,
        // with `Aperture::Video` (0) for USERD and VRAM PDB).
        let (pdb_lo, pdb_hi, limit_lo, limit_hi) = self.inst_pdb_words(pde3);
        self.pramin_write32(inst_vram + 0x200, pdb_lo);
        self.pramin_write32(inst_vram + 0x204, pdb_hi);
        self.pramin_write32(inst_vram + 0x208, limit_lo);
        self.pramin_write32(inst_vram + 0x20c, limit_hi);
        if !self.arch_mode.is_maxwell() {
            self.pramin_write32(inst_vram + 0x298, 0x1);
            self.pramin_write32(inst_vram + 0x29c, 0x0);
            self.pramin_write32(inst_vram + 0x2a0, pdb_lo);
            self.pramin_write32(inst_vram + 0x2a4, pdb_hi);
            for sc in 1..64u64 {
                let off = 0x2a0 + sc * 16;
                self.pramin_write32(inst_vram + off, 1);
                self.pramin_write32(inst_vram + off + 4, 1);
            }
        }
        let userd_lo = userd_vram as u32; // Aperture::Video = 0
        let userd_hi = ((userd_vram >> 32) as u32) & 0xff;
        self.pramin_write32(inst_vram + 0x08, userd_lo);
        self.pramin_write32(inst_vram + 0x0c, userd_hi);
        self.pramin_write32(inst_vram + 0x10, 0xface);
        self.pramin_write32(inst_vram + 0x30, 0x7fff_f902);
        self.pramin_write32(inst_vram + 0x48, SCRUB_GPFIFO_VA as u32);
        self.pramin_write32(
            inst_vram + 0x4c,
            (((SCRUB_GPFIFO_VA >> 32) as u32) & 0xff)
                | (SCRUB_GPFIFO_ENTRIES.trailing_zeros() << 16),
        );
        self.pramin_write32(inst_vram + 0x84, 0x2040_0000);
        self.pramin_write32(inst_vram + 0x94, 0x3000_0001);
        self.pramin_write32(inst_vram + 0x9c, 0x0000_0100);
        // hwtest 16: stock writes nothing at +0xac/+0xb8/+0xfc (PB-timeslice plumbing
        // from nouveau, disproved by the trace) — they stay 0.
        // Privileged CE channel: HCE_CTRL_PRIV (0xe4 = 0x20) + PRIV bit 8 (0xf4 = 0x1120).
        self.pramin_write32(inst_vram + 0xe4, 0x20);
        self.pramin_write32(inst_vram + 0xe8, u32::from(SCRUB_CHID));
        self.pramin_write32(inst_vram + 0xf4, 0x1120);
        self.pramin_write32(inst_vram + 0xf8, 0x1000_3080);
        self.pramin_write32(inst_vram + 0x218, 0);
        self.pramin_write32(inst_vram + 0x220, mb_vram as u32);
        self.pramin_write32(inst_vram + 0x224, (mb_vram >> 32) as u32);
        self.flush_bus();
        self.flush_tlb(pde3);

        let Ok(bind_word) = nv_rs_core::fifo::ccsr_binding(inst_vram, Aperture::Video) else {
            unsafe { nv_rs_bringup_note(self.pci, NOTE_SCRUB_CE, 7) };
            return;
        };
        let gpu_id = self.gpu_id;
        let _ = self.bind(gpu_id, u32::from(SCRUB_CHID), bind_word);
        let _ = self.enable(gpu_id, u32::from(SCRUB_CHID));

        self.scrub_ce.inst_vram = inst_vram;
        self.scrub_ce.userd_vram = userd_vram;
        self.scrub_ce.gpfifo_vram = ring_vram;
        self.scrub_ce.pb_vram = ring_vram + 0x1000;
        self.scrub_ce.sem_vram = ring_vram + 0x2000;
        self.scrub_ce.gp_put = 0;
        self.scrub_ce.seq = 0;
        self.scrub_ce.active = true;
        self.scrub_ce.retire_pending = false;

        if runlists.submit_runlist(self, gpu_id, SCRUB_RUNLIST) != status::OK {
            if self.stop_scrub_ce(runlists) {
                unsafe { nv_rs_bringup_note(self.pci, NOTE_SCRUB_CE, 8) };
            }
            return;
        }

        // Self-test: push SET_OBJECT(0xC3B5) + 1-word semaphore release (seq=1).
        let seq = 1u32;
        let dwords = unsafe {
            let scratch = &mut *core::ptr::addr_of_mut!(SCRUB_PB_SCRATCH);
            nv_rs_core::gpu::gv100_ce_scrub::encode_init_push(SCRUB_SEM_VA, seq, scratch)
        };
        match dwords {
            Some(n) if n > 0 => {
                if self.scrub_ce_submit(n, seq, 100_000, runlists) == ScrubCeOutcome::Done {
                    self.scrub_ce.seq = seq;
                    unsafe { nv_rs_bringup_note(self.pci, NOTE_SCRUB_CE, 0) };
                } else {
                    // Self-test never touched any user VRAM (only internal SCRUB_SEM_VA).
                    // Disable CE scrubber cleanly and fall back to PRAMIN CPU scrub instead of
                    // leaving `retire_pending = true` permanently (fixes #134 after stock unload).
                    self.scrub_ce.active = false;
                    self.scrub_ce.retire_pending = false;
                }
            }
            _ => {
                let _ = self.stop_scrub_ce(runlists);
                self.scrub_ce.active = false;
                self.scrub_ce.retire_pending = false;
                unsafe { nv_rs_bringup_note(self.pci, NOTE_SCRUB_CE, 9) };
            }
        }
    }

    /// Reads GV100 PTIMER (`TIMER_HI_REG`/`TIMER_LO_REG`) as a monotonic 64-bit nanosecond clock.
    fn read_ptimer_ns(&self) -> u64 {
        for _ in 0..8 {
            let hi1 = self.rd32(TIMER_HI_REG);
            let lo = self.rd32(TIMER_LO_REG);
            let hi2 = self.rd32(TIMER_HI_REG);
            if hi1 == hi2 {
                return (u64::from(hi1) << 32) | u64::from(lo);
            }
        }
        (u64::from(self.rd32(TIMER_HI_REG)) << 32) | u64::from(self.rd32(TIMER_LO_REG))
    }

    /// Stops, preempts, removes from runlist, and unbinds the internal CE scrubber channel
    /// (`_nv028267rm` sequence) so no in-flight memset can complete late after a failure/timeout.
    /// Rebuilds `SCRUB_RUNLIST` through the complete RM runlist owner (`runlists`) so any
    /// scheduled RM CE3 channels and UVM entries on runlist 7 remain intact.
    ///
    /// Returns `true` only when both `TSG_PREEMPT` and `NV_PFIFO_ENG_RUNLIST(7)` `PENDING` bits
    /// clear, the channel is no longer busy/loaded, and CCSR unbind completes. If any wait
    /// times out with `PENDING` still set, skips CCSR unbind to avoid racing PFIFO runlist
    /// parsing (`NV_PFIFO_INTR_0_BIND_ERROR`), leaves `scrub_ce.retire_pending = true` so
    /// subsequent calls retry retirement and block PRAMIN fallback, and returns `false`.
    #[inline(never)]
    fn stop_scrub_ce(&mut self, runlists: &dyn RunlistOwner) -> bool {
        self.scrub_ce.active = false;
        self.scrub_ce.retire_pending = true;
        let gpu_id = self.gpu_id;
        let _ = self.disable(gpu_id, u32::from(SCRUB_CHID));
        if (self.rd32(TSG_PREEMPT_REG) & (1 << 20)) != 0 {
            let mut cleared = false;
            for _ in 0..50_000 {
                if (self.rd32(TSG_PREEMPT_REG) & (1 << 20)) == 0 {
                    cleared = true;
                    break;
                }
                unsafe { nv_rs_os_busy_us(1) };
            }
            if !cleared {
                self.flush_bus();
                unsafe { nv_rs_bringup_note(self.pci, NOTE_SCRUB_CE, 0xdead_0002) };
                return false;
            }
        } else {
            let preempt_st = self.preempt_group(gpu_id, u32::from(SCRUB_TSG), true, None);
            if preempt_st != status::OK || (self.rd32(TSG_PREEMPT_REG) & (1 << 20)) != 0 {
                self.flush_bus();
                unsafe { nv_rs_bringup_note(self.pci, NOTE_SCRUB_CE, 0xdead_0002) };
                return false;
            }
        }
        let eng_rl_reg = 0x2284u64 + 8 * u64::from(SCRUB_RUNLIST);
        if (self.rd32(eng_rl_reg) & (1 << 20)) != 0 {
            let mut cleared = false;
            for _ in 0..50_000 {
                if (self.rd32(eng_rl_reg) & (1 << 20)) == 0 {
                    cleared = true;
                    break;
                }
                unsafe { nv_rs_os_busy_us(1) };
            }
            if !cleared {
                self.flush_bus();
                unsafe { nv_rs_bringup_note(self.pci, NOTE_SCRUB_CE, 0xdead_0003) };
                return false;
            }
        }
        let submit_st = runlists.submit_runlist(self, gpu_id, SCRUB_RUNLIST);
        self.runlist_flush(gpu_id);
        if submit_st != status::OK {
            self.flush_bus();
            unsafe { nv_rs_bringup_note(self.pci, NOTE_SCRUB_CE, 0xdead_0003) };
            return false;
        }
        // Poll NV_PFIFO_ENG_RUNLIST(SCRUB_RUNLIST) PENDING bit (bit 20) after submit_runlist
        // so PFIFO finishes latching the updated runlist before we inspect channel status.
        if (self.rd32(eng_rl_reg) & (1 << 20)) != 0 {
            let mut cleared = false;
            for _ in 0..50_000 {
                if (self.rd32(eng_rl_reg) & (1 << 20)) == 0 {
                    cleared = true;
                    break;
                }
                unsafe { nv_rs_os_busy_us(1) };
            }
            if !cleared {
                self.flush_bus();
                unsafe { nv_rs_bringup_note(self.pci, NOTE_SCRUB_CE, 0xdead_0003) };
                return false;
            }
        }
        // Poll CCSR until BUSY (bit 1) and PBDMA/engine loaded bits (2, 3, 6) clear.
        let mut idle = false;
        for _ in 0..50_000 {
            let ch_flags = nv_rs_core::mmu::gv100_channel::channel_status_flags(
                self.channel_status(gpu_id, u32::from(SCRUB_CHID)),
            );
            if (ch_flags & (2 | 4 | 8 | 64)) == 0 {
                idle = true;
                break;
            }
            unsafe { nv_rs_os_busy_us(1) };
        }
        if !idle {
            self.flush_bus();
            unsafe { nv_rs_bringup_note(self.pci, NOTE_SCRUB_CE, 0xdead_0004) };
            return false;
        }
        let _ = self.unbind(gpu_id, u32::from(SCRUB_CHID));
        self.flush_bus();
        self.scrub_ce.retire_pending = false;
        true
    }

    /// Submits `dwords` already encoded in `SCRUB_PB_SCRATCH` to the internal GV100 CE channel,
    /// rings the GV100 usermode doorbell (`0x810090`), and polls completion semaphore == `seq`.
    #[inline(never)]
    fn scrub_ce_submit(
        &mut self,
        dwords: usize,
        seq: u32,
        timeout_us: u32,
        runlists: &dyn RunlistOwner,
    ) -> ScrubCeOutcome {
        if self.scrub_ce.retire_pending {
            return if self.stop_scrub_ce(runlists) {
                ScrubCeOutcome::Unavailable
            } else {
                ScrubCeOutcome::RetirePending
            };
        }
        if !self.scrub_ce.active || dwords == 0 {
            return ScrubCeOutcome::Unavailable;
        }
        let pb_vram = self.scrub_ce.pb_vram;
        unsafe {
            let scratch = &*core::ptr::addr_of!(SCRUB_PB_SCRATCH);
            for i in 0..dwords {
                self.pramin_write32(pb_vram + (i as u64) * 4, scratch[i]);
            }
        }
        let slot = u64::from(self.scrub_ce.gp_put & (SCRUB_GPFIFO_ENTRIES - 1));
        let gp = nv_rs_core::gpu::gv100_ce_scrub::encode_gpfifo_entry(SCRUB_PB_VA, dwords as u32);
        let gp_off = self.scrub_ce.gpfifo_vram + slot * 8;
        self.pramin_write32(gp_off, gp[0]);
        self.pramin_write32(gp_off + 4, gp[1]);
        let next_put = (self.scrub_ce.gp_put + 1) & (SCRUB_GPFIFO_ENTRIES - 1);
        self.pramin_write32(self.scrub_ce.userd_vram + 0x8c, next_put);
        self.flush_bus();
        self.wr32(USERMODE_DOORBELL_REG, u32::from(SCRUB_CHID));
        self.scrub_ce.gp_put = next_put;

        let sem_vram = self.scrub_ce.sem_vram;
        // Fast non-sleeping poll for small scrubs (<= ~500 us).
        for iter in 0..256u32 {
            if self.pramin_read32(sem_vram) == seq {
                return ScrubCeOutcome::Done;
            }
            if iter >= 32 {
                unsafe { nv_rs_os_busy_us(1) };
            }
        }
        // Yielding poll bounded by GV100 PTIMER (`TIMER_HI`/`TIMER_LO`, ns) so `timeout_us`
        // is honored accurately regardless of kernel HZ without starving a CPU.
        let start_ns = self.read_ptimer_ns();
        let timeout_ns = u64::from(timeout_us).saturating_mul(1_000);
        let safety_ticks = timeout_us.div_ceil(1_000).max(10).saturating_mul(2);
        for _ in 0..safety_ticks {
            unsafe { nv_rs_os_schedule_tick() };
            if self.pramin_read32(sem_vram) == seq {
                return ScrubCeOutcome::Done;
            }
            let elapsed_ns = self.read_ptimer_ns().wrapping_sub(start_ns);
            if elapsed_ns >= timeout_ns {
                break;
            }
        }
        // Fail-closed: stop/preempt/unbind CE scrubber so timed-out work cannot zero live VRAM later.
        crate::rmapi_node::signal_hbm_instability(self.gpu_id);
        if self.stop_scrub_ce(runlists) {
            unsafe { nv_rs_bringup_note(self.pci, NOTE_SCRUB_CE, 0xdead_0001) };
            ScrubCeOutcome::Unavailable
        } else {
            ScrubCeOutcome::RetirePending
        }
    }

    /// Hardware-zeroes a physical VRAM range `[dst_phys, dst_phys + bytes)` using GV100 CE `0xC3B5`.
    #[inline(never)]
    pub fn scrub_ce_memset_zero(
        &mut self,
        dst_phys: u64,
        bytes: u64,
        runlists: &dyn RunlistOwner,
    ) -> ScrubCeOutcome {
        if self.scrub_ce.retire_pending {
            return if self.stop_scrub_ce(runlists) {
                ScrubCeOutcome::Unavailable
            } else {
                ScrubCeOutcome::RetirePending
            };
        }
        if !self.scrub_ce.active || bytes == 0 {
            return ScrubCeOutcome::Unavailable;
        }
        let mut cur = dst_phys;
        let mut rem = bytes;
        while rem > 0 {
            let seq = self.scrub_ce.seq.wrapping_add(1).max(1);
            let encoded = unsafe {
                let scratch = &mut *core::ptr::addr_of_mut!(SCRUB_PB_SCRATCH);
                nv_rs_core::gpu::gv100_ce_scrub::encode_memset_zero_push(
                    cur,
                    rem,
                    SCRUB_SEM_VA,
                    seq,
                    scratch,
                )
            };
            let Some((dwords, covered)) = encoded else {
                return ScrubCeOutcome::Unavailable;
            };
            if dwords == 0 || covered == 0 {
                break;
            }
            match self.scrub_ce_submit(dwords, seq, 2_000_000, runlists) {
                ScrubCeOutcome::Done => {}
                other => return other,
            }
            self.scrub_ce.seq = seq;
            cur = cur.wrapping_add(covered);
            rem -= covered;
        }
        ScrubCeOutcome::Done
    }

    /// Hardware-copies `bytes` between physical VRAM addresses using GV100 CE `0xC3B5`.
    #[inline(never)]
    pub fn scrub_ce_copy(
        &mut self,
        dst_phys: u64,
        src_phys: u64,
        bytes: u64,
        runlists: &dyn RunlistOwner,
    ) -> ScrubCeOutcome {
        if self.scrub_ce.retire_pending {
            return if self.stop_scrub_ce(runlists) {
                ScrubCeOutcome::Unavailable
            } else {
                ScrubCeOutcome::RetirePending
            };
        }
        if !self.scrub_ce.active || bytes == 0 {
            return ScrubCeOutcome::Unavailable;
        }
        let mut cur_dst = dst_phys;
        let mut cur_src = src_phys;
        let mut rem = bytes;
        while rem > 0 {
            let seq = self.scrub_ce.seq.wrapping_add(1).max(1);
            let encoded = unsafe {
                let scratch = &mut *core::ptr::addr_of_mut!(SCRUB_PB_SCRATCH);
                nv_rs_core::gpu::gv100_ce_scrub::encode_memcopy_push(
                    cur_dst,
                    cur_src,
                    rem,
                    SCRUB_SEM_VA,
                    seq,
                    scratch,
                )
            };
            let Some((dwords, covered)) = encoded else {
                return ScrubCeOutcome::Unavailable;
            };
            if dwords == 0 || covered == 0 {
                break;
            }
            match self.scrub_ce_submit(dwords, seq, 2_000_000, runlists) {
                ScrubCeOutcome::Done => {}
                other => return other,
            }
            self.scrub_ce.seq = seq;
            cur_dst = cur_dst.wrapping_add(covered);
            cur_src = cur_src.wrapping_add(covered);
            rem -= covered;
        }
        ScrubCeOutcome::Done
    }

    /// Returns a per-TSG GR MAIN context buffer in VRAM, initializing it on first use by
    /// copying the immutable FECS-saved golden context image (`gr_ctx_vram`, `_nv033210rm`).
    /// Propagates `NV_ERR_TIMEOUT` (`0x65`) when a timed-out CE scrub/copy cannot be retired so
    /// callers fail channel registration instead of binding a GR channel without its context.
    #[inline(never)]
    pub fn gr_context_buffer_for_group(
        &mut self,
        group_id: u32,
        runlists: &dyn RunlistOwner,
    ) -> Result<(u64, u64), NvStatus> {
        let main_sz = self.gr_ctx_sizes[0].size;
        if self.gr_ctx_vram == 0 || main_sz == 0 {
            return Ok((0, 0));
        }
        for slot in self.tsg_gr_ctxs.iter() {
            if slot.active && slot.group_id == group_id {
                return Ok((slot.vram, main_sz));
            }
        }
        // Resolve any already-pending CE retirement BEFORE selecting an inactive cached slot
        // or allocating fresh VRAM from the monotonic internal arena.
        if self.scrub_ce.retire_pending && !self.stop_scrub_ce(runlists) {
            return Err(NvStatus(0x65));
        }
        if let Some(pos) = self.tsg_gr_ctxs.iter().position(|s| !s.active) {
            let vram = if self.tsg_gr_ctxs.as_slice()[pos].vram != 0 {
                self.tsg_gr_ctxs.as_slice()[pos].vram
            } else {
                match self.alloc_vram(main_sz, 0x1000) {
                    Some(v) => v,
                    None => return Ok((self.gr_ctx_vram, main_sz)),
                }
            };
            match self.golden_ctx_copy(vram, main_sz, runlists) {
                ScrubCeOutcome::Done => {}
                ScrubCeOutcome::Unavailable => {
                    self.pramin_copy(vram, self.gr_ctx_vram, main_sz);
                    self.flush_bus();
                }
                ScrubCeOutcome::RetirePending => {
                    // Quarantine only this destination that actually received a submitted copy
                    // whose CE retirement failed.
                    self.tsg_gr_ctxs.as_mut_slice()[pos].vram = 0;
                    return Err(NvStatus(0x65));
                }
            }
            self.tsg_gr_ctxs.as_mut_slice()[pos] = TsgGrCtx {
                active: true,
                group_id,
                vram,
            };
            self.gm107_chan_ctx_header_fixup(vram);
            return Ok((vram, main_sz));
        }
        let vram = match self.alloc_vram(main_sz, 0x1000) {
            Some(v) => v,
            None => return Ok((self.gr_ctx_vram, main_sz)),
        };
        match self.golden_ctx_copy(vram, main_sz, runlists) {
            ScrubCeOutcome::Done => {}
            ScrubCeOutcome::Unavailable => {
                self.pramin_copy(vram, self.gr_ctx_vram, main_sz);
                self.flush_bus();
            }
            ScrubCeOutcome::RetirePending => return Err(NvStatus(0x65)),
        }
        let _ = self.tsg_gr_ctxs.push(TsgGrCtx {
            active: true,
            group_id,
            vram,
        });
        self.gm107_chan_ctx_header_fixup(vram);
        Ok((vram, main_sz))
    }

    /// 29af: physical address of the page behind GOLDEN_CTX_VA in the golden page tables.
    /// Assumes the golden image is physically contiguous from there (it is one VRAM
    /// allocation mapped page by page); only the first page is resolved.
    fn golden_ctx_phys(&mut self) -> Option<u64> {
        if self.golden_pdb == 0 {
            return None;
        }
        let walk = mmu_v1::walk_va(GOLDEN_CTX_VA, self.maxwell_big_page_shift()).ok()?;
        let pde_addr = self.golden_pdb + u64::from(walk.pde_index) * 8;
        let raw_pde = u64::from(self.pramin_read32(pde_addr))
            | (u64::from(self.pramin_read32(pde_addr + 4)) << 32);
        let dec = mmu_v1::decode_pde_multi(raw_pde);
        if dec.aperture_small != mmu_v1::PdeAperture::VideoMemory || dec.addr_small == 0 {
            return None;
        }
        let pte_addr = dec.addr_small + u64::from(walk.small_pte_index) * 8;
        let raw_pte = u64::from(self.pramin_read32(pte_addr))
            | (u64::from(self.pramin_read32(pte_addr + 4)) << 32);
        let pte = mmu_v1::decode_pte(raw_pte);
        if pte.valid && pte.phys_addr != 0 { Some(pte.phys_addr) } else { None }
    }

    /// 29ae: copy the golden GR image into a per-TSG context. On Maxwell the scrub CE path
    /// (GV100 class 0xC3B5) can report Done without copying: channel 0 then held a header
    /// without the image size and FECS rejected it (the 0x600dc0de check at +0xfc), so
    /// GPCCS never loaded and SET_OBJECT stalled in PBDMA0. Maxwell copies over PRAMIN.
    fn golden_ctx_copy(
        &mut self,
        vram: u64,
        main_sz: u64,
        runlists: &dyn RunlistOwner,
    ) -> ScrubCeOutcome {
        if self.arch_mode.is_maxwell() {
            // 29af: the golden image FECS saved lives behind GOLDEN_CTX_VA in the golden
            // page tables (where the 0x4747_07xx header notes read it), not necessarily at
            // gr_ctx_vram. Resolve it the same way and copy from there.
            let golden_phys = self.golden_ctx_phys().unwrap_or(0);
            self.note_bringup(0x4747_0e8c, self.gr_ctx_vram as u32);
            self.note_bringup(0x4747_0e8d, golden_phys as u32);
            self.note_bringup(0x4747_0e8e, (golden_phys >> 32) as u32);
            let src = if golden_phys != 0 { golden_phys } else { self.gr_ctx_vram };
            self.pramin_copy(vram, src, main_sz);
            self.flush_bus();
            self.note_bringup(0x4747_0e88, self.pramin_read32(vram + 0x4));
            self.note_bringup(0x4747_0e89, self.pramin_read32(vram + 0xfc));
            return ScrubCeOutcome::Done;
        }
        self.scrub_ce_copy(vram, self.gr_ctx_vram, main_sz, runlists)
    }

    /// hwtest 24 (stock mmiotrace, CUDA channel ctx header after the golden copy): stock
    /// writes +0xf4 = 0 and +0xf8 = 0 (save/restore op counts, as nvgpu
    /// load_golden_ctx_image does), +0x1c = 1, +0x20 = 0, +0x28 = 0, +0x2c = 0. The patch
    /// list (+0x10/+0x14/+0x18) and priv access map (+0xa0..+0xa8) are not done here yet:
    /// patch_count stays 0 and the map config stays as golden.
    fn gm107_chan_ctx_header_fixup(&mut self, vram: u64) {
        if !self.arch_mode.is_maxwell() {
            return;
        }
        self.pramin_write32(vram + 0xf4, 0);
        self.pramin_write32(vram + 0xf8, 0);
        self.pramin_write32(vram + 0x1c, 1);
        self.pramin_write32(vram + 0x20, 0);
        self.pramin_write32(vram + 0x28, 0);
        self.pramin_write32(vram + 0x2c, 0);
        // hwtest 25: patch list (+0x10 = 26 entries, +0x14/18 = patch buffer VA) and
        // priv access map (+0xa0 = 2 USE_MAP, +0xa4/a8 = map VA), per stock's per-channel
        // header written via BAR2 after the golden copy.
        self.pramin_write32(vram + 0x10, 26);
        self.pramin_write32(vram + 0x14, (GOLDEN_PATCH_BUF_VA as u32) & 0xffff_ffff);
        self.pramin_write32(vram + 0x18, (GOLDEN_PATCH_BUF_VA >> 32) as u32);
        self.pramin_write32(vram + 0xa0, 2);
        self.pramin_write32(vram + 0xa4, (GOLDEN_PRIV_MAP_VA as u32) & 0xffff_ffff);
        self.pramin_write32(vram + 0xa8, (GOLDEN_PRIV_MAP_VA >> 32) as u32);
        self.flush_bus();
        self.note_bringup(0x4747_0b00, self.pramin_read32(vram + 0xf4));
        self.note_bringup(0x4747_0b01, self.pramin_read32(vram + 0xf8));
        // hwtest 25: header readback of the patch list + priv map fields.
        self.note_bringup(NOTE_PATCH_PRIV_HEADER_BASE, self.pramin_read32(vram + 0x10));
        self.note_bringup(NOTE_PATCH_PRIV_HEADER_BASE + 1, self.pramin_read32(vram + 0x14));
        self.note_bringup(NOTE_PATCH_PRIV_HEADER_BASE + 2, self.pramin_read32(vram + 0x18));
        self.note_bringup(NOTE_PATCH_PRIV_HEADER_BASE + 3, self.pramin_read32(vram + 0xa0));
        self.note_bringup(NOTE_PATCH_PRIV_HEADER_BASE + 4, self.pramin_read32(vram + 0xa4));
        self.note_bringup(NOTE_PATCH_PRIV_HEADER_BASE + 5, self.pramin_read32(vram + 0xa8));
    }

    /// Returns `(va, phys, size)` triples for the 3 global GR circular buffers
    /// (`BUNDLE_CB`, `PAGEPOOL`, `ATTRIBUTE_CB`) referenced by the saved golden context.
    pub fn global_ctx_buffers_phys(&self) -> [(u64, u64, u64); 5] {
        let attrib_bytes = u64::from(GOLDEN_ATTRIB_CB_SIZE).div_ceil(0x1000) * 0x1000;
        [
            (
                GOLDEN_BUNDLE_CB_VA,
                self.bundle_cb_phys,
                u64::from(GOLDEN_BUNDLE_CB_SIZE),
            ),
            (GOLDEN_PAGEPOOL_VA, self.pagepool_phys, GOLDEN_PAGEPOOL_SIZE),
            (GOLDEN_ATTRIB_CB_VA, self.attrib_cb_phys, attrib_bytes),
            // hwtest 25: patch buffer + priv access map ride the same channel-tree map.
            (GOLDEN_PATCH_BUF_VA, self.patch_buf_phys, GOLDEN_PATCH_BUF_SIZE),
            (GOLDEN_PRIV_MAP_VA, self.priv_map_phys, GOLDEN_PRIV_MAP_SIZE),
        ]
    }

    #[inline(never)]
    pub fn deactivate(&mut self) {
        self.scrub_ce.active = false;
        self.scrub_ce.retire_pending = false;
        self.restore_bar1_extended_pde1();
        self.disable_replayable_fault_buffer();
        self.disarm_pgraph_irq();
        if self.active && !self.pci.is_null() {
            // Exact `_nv028267rm` teardown order (0x20 -> 0x10 -> 0x08/0x04 -> 0x01):
            // 1. Disable all channels ever bound/enabled (`0x800004 + 8*ch |= 0x800`).
            for &ch in self.tracked_channels.as_slice() {
                let reg = CCSR_BASE + 4 + 8 * u64::from(ch);
                let cur = self.rd32(reg);
                self.wr32(reg, cur | 0x800);
            }
            // 2. Preempt all TSGs ever scheduled (`_nv040364rm` + `_nv028338rm`:
            //    write `0x2634 = 0x0100_0000 | tsg`, poll `0x2634 & (1 << 20) == 0`).
            for &entry in self.tracked_tsgs.as_slice() {
                if matches!(entry.runlist, 1..=5) {
                    continue;
                }
                self.wr32(TSG_PREEMPT_REG, 0x0100_0000 | (entry.tsg_id & 0xfff));
                for _ in 0..50_000 {
                    if self.rd32(TSG_PREEMPT_REG) & (1 << 20) == 0 {
                        break;
                    }
                    unsafe { nv_rs_os_busy_us(1) };
                }
            }
            // 3. Stop & drain all used runlists (`_nv028277rm` + `_nv028181rm` + `_nv028101rm`):
            //    disable scheduling (`0x2630`), submit empty runlists (`entries = 0`),
            //    runlist preempt (`0x2638 = mask`, poll `0x2638 & mask == 0`), re-enable `0x2630`.
            if self.used_runlists != 0 {
                let sched = self.rd32(SCHED_DISABLE_REG);
                self.wr32(SCHED_DISABLE_REG, sched | self.used_runlists);
                for rl in 0..MAX_RUNLISTS {
                    if (self.used_runlists >> rl) & 1 != 0 {
                        let idx = usize::from(self.runlist_flip[rl]);
                        let buf = self.runlist_bufs[rl][idx];
                        self.flush_bus();
                        self.wr32(RUNLIST_BASE_REG, (buf >> 12) as u32);
                        self.wr32(RUNLIST_SUBMIT_REG, (rl as u32) << 20);
                        self.runlist_flip[rl] ^= 1;
                    }
                }
                self.wr32(RUNLIST_PREEMPT_REG, self.used_runlists);
                for _ in 0..50_000 {
                    if self.rd32(RUNLIST_PREEMPT_REG) & self.used_runlists == 0 {
                        break;
                    }
                    unsafe { nv_rs_os_busy_us(1) };
                }
                let sched = self.rd32(SCHED_DISABLE_REG);
                self.wr32(SCHED_DISABLE_REG, sched & !self.used_runlists);
            }
            // 4. Unbind all channels ever bound (`_nv027719rm`: `0x800000 + 8*ch = 0`).
            for &ch in self.tracked_channels.as_slice() {
                self.wr32(CCSR_BASE + 8 * u64::from(ch), 0);
            }
            // If a replayable MMU fault (NV_PMC_INTR_0 bit 9 = 0x200) is pending, cancel
            // all stalled replayable faults globally (`REPLAY_CANCEL_GLOBAL` = 4 << 3) so
            // PGRAPH can drain and `gr_unload` never times out.
            if (self.rd32(0x100) & 0x200) != 0 {
                for _ in 0..10_000 {
                    if (self.rd32(0x10_0c80) & 0x00ff_0000) != 0 {
                        break;
                    }
                }
                self.wr32(0x10_0cb8, 0);
                self.wr32(0x10_0cec, 0);
                // TRIGGER | ALL_VA | ALL_PDB | REPLAY_CANCEL_GLOBAL (4<<3) | SYS_MEMBAR | ACK_GLOBALLY
                self.wr32(0x10_0cbc, 0x8000_00e3);
                for _ in 0..10_000 {
                    if (self.rd32(0x10_0c80) & 0x8000) != 0 {
                        break;
                    }
                }
            }
            // If a non-replayable HUB MMU fault (`0x100e60` VALID bit 31) or a stuck TSG
            // preempt (`0x2634` PENDING bit 20) is latched, reset CE0..CE8 via `NV_PMC_ENABLE`
            // and clear PFIFO/PBDMA/MMU fault status so PMU unbind (`_nv052303rm`) and ACR
            // WPR unlock never time out and leave BAR0 leaked across module reloads.
            if (!self.arch_mode.is_maxwell() && (self.rd32(0x10_0e60) & 0x8000_0000) != 0)
                || (self.rd32(TSG_PREEMPT_REG) & (1 << 20)) != 0
            {
                const PMC_ENABLE_ALL_CE: u32 = (1 << 6)
                    | (1 << 7)
                    | (1 << 9)
                    | (1 << 10)
                    | (1 << 11)
                    | (1 << 21)
                    | (1 << 22)
                    | (1 << 23)
                    | (1 << 24);
                let pmc = self.rd32(0x200);
                self.wr32(0x200, pmc & !PMC_ENABLE_ALL_CE);
                let _ = self.rd32(0x200);
                unsafe { nv_rs_os_busy_us(20) };
                self.wr32(0x200, pmc | PMC_ENABLE_ALL_CE);
                let _ = self.rd32(0x200);
                unsafe { nv_rs_os_busy_us(20) };
            }
            self.clear_pfifo_pbdma_intrs();
            // Acknowledge any pending FIFO runlist/PGRAPH interrupts so PGRAPH can go idle.
            let rl_evt = self.rd32(0x2a00);
            if rl_evt != 0 {
                self.wr32(0x2a00, rl_evt);
            }
            let gr_intr = self.rd32(0x40_0100);
            if gr_intr != 0 {
                self.wr32(0x40_0100, gr_intr);
            }
            let _ = self.rd32(0x2100);
            self.flush_bus();
            let _ = nv_rs_core::gpu::gr_golden::wait_gr_idle(self);
        }
        self.disarm_pgraph_irq();
        // Keep `bound_irq_handle` intact across deactivate/reactivate: `irq_adapter`
        // keeps `owner->context` bound to this `LiveEngine` slot and returns `-EBUSY`
        // on a second `nv_rs_irq_bind()` for the same handle (`arm_pgraph_irq` compares
        // `self.bound_irq_handle == raw`).
        if !self.pci.is_null() {
            for peer_id in 0..8usize {
                let slot = self.p2p_peers[peer_id];
                if slot.remote_gpu_id != 0 {
                    if slot.is_nvlink {
                        nv_rs_core::gpu::nvlink_gv100::clear_hshub_peer(self, peer_id as u8);
                    } else {
                        self.destroy_p2p_mailbox_slot(peer_id as u8);
                    }
                }
            }
        }
        for slot in self.p2p_peers.iter_mut() {
            unsafe { core::ptr::write_volatile(slot, P2pPeerSlot::empty()) };
        }
        self.nvlink_ready = false;
        self.nvlink_phy_init_done = false;
        for link in self.nvlink_links.iter_mut() {
            unsafe {
                core::ptr::write_volatile(
                    link,
                    nv_rs_core::gpu::nvlink::NvlinkLiveLinkInfo {
                        active: false,
                        remote_gpu_id: 0,
                        remote_link: 0,
                    },
                );
            }
        }
        self.used_runlists = 0;
        self.clear_and_free();
        self.clear_pfifo_pbdma_intrs();
        self.active = false;
        self.gr_ctx_vram = 0;
        self.bundle_cb_phys = 0;
        self.pagepool_phys = 0;
        self.attrib_cb_phys = 0;
        self.patch_buf_phys = 0;
        self.priv_map_phys = 0;
        self.bar1_identity_base = 0;
        self.rm_default_pdb = 0;
        self.gpu_id = 0;
        self.pci = core::ptr::null_mut();
    }

    /// Clears one GV100 hardware PCIe P2P Mailbox peer slot (`_nv018452rm`
    /// `busDestroyMailbox_GP100`/`GV100`).
    #[inline(never)]
    pub fn destroy_p2p_mailbox_slot(&self, peer_id: u8) {
        if self.pci.is_null() || peer_id >= 8 {
            return;
        }
        let off = u64::from(peer_id) * 0x40;
        self.wr32(0x13_9048 + off, 0);
        self.wr32(0x13_904c + off, 0);
        self.wr32(0x13_9050 + off, 0);
        self.wr32(0x13_9054 + off, 0);
        self.wr32(0x13_9058 + off, 0);
        self.wr32(0x13_905c + off, 0);
        self.wr32(0x13_92fc + off, 0);
        self.wr32(0x13_9300 + off, 0);
        self.wr32(0x13_9064 + off, 0x7_ffff);
    }

    /// Issues an architecture-exact GPU MMU TLB invalidate + FB flush:
    /// - Maxwell (`GM107`–`GM206`): `_nv040940rm` + `_nv040663rm` (`0x100cb8` only, never `0x100cec`).
    /// - Pascal (`GP100`–`GP108`): `_nv040941rm` + `_nv040663rm` (`0x100cb8` + `0x100cec`).
    /// - Volta (`GV100`): existing exact GV100 sequence (unchanged).
    #[inline(never)]
    pub fn flush_tlb(&mut self, pdb_phys: u64) {
        if !self.active || pdb_phys == 0 {
            return;
        }
        let pdb_in_vram = pdb_phys >= self.vram_floor
            && pdb_phys < self.vram_floor.saturating_add(512 * 1024 * 1024);
        let pdb_is_sysmem = !pdb_in_vram;
        match self.arch_mode {
            EngineArchMode::Maxwell(_) => {
                let ops = mmu_v1::encode_tlb_invalidate_mmio(mmu_v1::TlbInvalidateParams {
                    pdb_phys,
                    pdb_is_sysmem,
                    all_va: true,
                    all_pdb: true,
                    hubtlb_only: false,
                    sys_membar: true,
                    ack_type: 1,
                });
                for op in ops {
                    self.exec_legacy_mmio(op);
                }
                self.flush_bus();
                return;
            }
            EngineArchMode::Pascal(_) => {
                let ops =
                    mmu_v2_pascal::encode_tlb_invalidate_mmio(mmu_v2_pascal::TlbInvalidateParams {
                        pdb_phys,
                        pdb_is_sysmem,
                        all_va: true,
                        all_pdb: true,
                        replay_mode: 0,
                        sys_membar: true,
                        ack_type: 1,
                        cache_level: 0,
                    });
                for op in ops {
                    self.exec_legacy_mmio(op);
                }
                self.flush_bus();
                return;
            }
            EngineArchMode::VoltaGv100 | EngineArchMode::GspRm(_) => {}
        }
        for _ in 0..10_000 {
            if self.rd32(0x10_0c80) & 0x00ff_0000 != 0 {
                break;
            }
        }
        let lo = (((pdb_phys >> 12) as u32) << 4) | 0x2;
        let hi = ((pdb_phys >> 40) & 0xf_ffff) as u32;
        self.wr32(0x10_0cb8, lo);
        self.wr32(0x10_0cec, hi);
        self.wr32(0x10_0cbc, 0x8000_00c3);
        for _ in 0..10_000 {
            if self.rd32(0x10_0c80) & 0x8000 != 0 {
                break;
            }
        }
        // GV100 requires 2 post-invalidate membars to flush HSHUB (`uvm_volta.c:73-76`, bug 1975028).
        self.flush_bus();
        self.flush_bus();
    }

    /// Executes one `legacy_hal::MmioOp` against this GPU's BAR0 space.
    #[inline(never)]
    fn exec_legacy_mmio(&self, op: MmioOp) -> u32 {
        match op {
            MmioOp::Write32 { reg, val } => {
                self.wr32(u64::from(reg), val);
                0
            }
            MmioOp::Read32 { reg } => self.rd32(u64::from(reg)),
            MmioOp::Poll32 { reg, mask, expect } => {
                let mut v = 0u32;
                for _ in 0..10_000 {
                    v = self.rd32(u64::from(reg));
                    if (v & mask) == expect {
                        break;
                    }
                }
                v
            }
        }
    }

    /// Byte-wise volatile reset of MIG and PMU loop state (avoids LLVM `memset`/`memcpy` GOT relocs).
    #[inline(never)]
    fn reset_mig_and_pmu_defaults(&mut self, active_fan: bool) {
        self.mig_mgr.hw_supported = false;
        self.mig_mgr.mig_enabled = false;
        self.mig_mgr.static_info_ready = false;
        self.mig_mgr.active_swizzle_mask = 0;
        self.mig_mgr.used_mem_slices = 0;
        self.mig_mgr.instance_count = 0;
        self.mig_mgr.ci_count = 0;
        for inst in self.mig_mgr.instances.iter_mut() {
            unsafe { core::ptr::write_volatile(&mut inst.valid, false) };
        }
        for ci in self.mig_mgr.compute_instances.iter_mut() {
            unsafe { core::ptr::write_volatile(&mut ci.valid, false) };
        }
        self.clock_perf.current_pstate = 0;
        for c in self.clock_perf.perf_counters.iter_mut() {
            unsafe { core::ptr::write_volatile(c, 0) };
        }
        self.power_policy.disabled = false;
        self.power_policy.policy_type = 1;
        self.power_policy.limit_mw = self.power_policy.default_limit_mw;
        self.fan_policy = if active_fan {
            FanPolicyState::active_default()
        } else {
            FanPolicyState::passive_board()
        };
        self.last_throttle = ThermalThrottleLevel::Nominal;
    }

    /// hwtest 8: record a bring-up note from anywhere in the engine (no-op without a BAR0
    /// handle). Same sink as the `note` closures in `activate_legacy`/`run_gm107_golden`.
    #[inline(never)]
    pub fn note_bringup(&self, code: u32, value: u32) {
        if !self.pci.is_null() {
            unsafe { nv_rs_bringup_note(self.pci, code, value) };
        }
    }

    /// Activates the live engine for a Maxwell (`GM107`–`GM206`) or Pascal (`GP100`–`GP108`)
    /// GPU using `nv_rs_core::gpu::legacy_hal`.
    #[inline(never)]
    pub fn activate_legacy(
        &mut self,
        gpu_id: u32,
        pci: *mut c_void,
        profile: &'static LegacyChipProfile,
        main_ctx_size: u64,
        vram_bytes: u64,
    ) {
        self.gpu_id = gpu_id;
        self.pci = pci;
        // 29ar: Maxwell has no 2 MiB pages; a HUGE answer made CUDA place its next
        // allocation inside the rounded-up previous one (cuMemAlloc -> 208 ALREADY_MAPPED).
        nv_rs_core::rmapi::memory::set_huge_pages_supported(!profile.id.is_maxwell());
        self.arch_mode = if profile.id.is_maxwell() {
            EngineArchMode::Maxwell(profile.id)
        } else {
            EngineArchMode::Pascal(profile.id)
        };
        self.num_channels = profile.max_channels;
        let total = if vram_bytes >= 256 * 1024 * 1024 {
            vram_bytes
        } else {
            16 * 1024 * 1024 * 1024
        };
        let reserved = legacy_engine_reserve(total);
        self.vram_floor = total.saturating_sub(reserved);
        self.vram_cursor = total.saturating_sub(48 * 1024 * 1024);
        self.reset_mig_and_pmu_defaults(true);
        self.used_runlists = 0;
        self.rl0_pre_submit_noted = false;
        self.tracked_tsgs.clear_and_free();
        self.tracked_channels.clear_and_free();
        self.vram_holes.clear_and_free();
        if let Some(dummy) = self.alloc_vram(0x1000, 0x1000) {
            self.pramin_zero(dummy, 0x1000);
            self.dummy_page = dummy;
        }
        for rl in 0..MAX_RUNLISTS {
            for b in 0..2 {
                if let Some(addr) = self.alloc_vram(RUNLIST_BYTES, 0x1000) {
                    self.runlist_bufs[rl][b] = addr;
                }
            }
            self.runlist_flip[rl] = 0;
        }
        let main_sz = if main_ctx_size != 0 {
            main_ctx_size
        } else {
            0x18_0000
        };
        self.gr_ctx_sizes[0] = ContextBuffer {
            size: main_sz,
            alignment: 0x1000,
        };
        self.gr_ctx_sizes[1] = ContextBuffer {
            size: 0x1000,
            alignment: 0x1000,
        };
        self.gr_ctx_count = 2;
        if let Some(ctx_vram) = self.alloc_vram(main_sz, 0x1000) {
            self.pramin_zero(ctx_vram, main_sz);
            self.gr_ctx_vram = ctx_vram;
        }
        // Channels with RM-owned USERD (chid * 512 from VRAM 0, reached through BAR1) need
        // NV_PFIFO_BAR1_BASE (0x2254) valid (bit 28). [O] Without it a GM107 raises
        // BIND_ERROR 2 (SNOOP_WITHOUT_BAR1) and the runlist never leaves PENDING; stock
        // leaves 0x10000000 here.
        self.wr32(0x2254, 0x1000_0000);
        // GM107 golden GR context: replay the GM10x netlist register lists (regions
        // 4/5/6/7) onto the bound scratch context and save it with FECS method 0x09
        // (WFI_GOLDEN_SAVE), so per-TSG contexts clone a real golden image instead of
        // the zero-filled placeholder. Fail-closed (matches the GV100 `activate`
        // contract): a failed golden leaves the engine inactive.
        // Enable the engine so the V1 page-directory helpers work, then build the
        // GM107 golden context (fail-closed: a failed golden leaves it inactive).
        self.active = true;
        if profile.id == nv_rs_core::gpu::legacy_hal::chip::ChipId::Gm107 {
            self.active = self.run_gm107_golden(main_sz);
            // hwtest 6 diff (stock `regs-s5.txt` vs ours `regs-golden6r.txt`): read the
            // GR-init tail and the four checked-but-unwritten registers at the end of
            // bring-up, so the next run sees their state even when the golden bailed early.
            let note = |code: u32, value: u32| unsafe {
                nv_rs_bringup_note(pci, code, value)
            };
            note(NOTE_GM107_TAIL_GR_FIFO, self.rd32(0x400500));
            note(NOTE_GM107_TAIL_DISABLE, self.rd32(0x400100));
            note(NOTE_GM107_TAIL_INTR, self.rd32(0x40013c));
            note(NOTE_GM107_TAIL_FECS_CTRL, self.rd32(0x409c24));
            note(NOTE_GM107_TAIL_PFIFO, self.rd32(0x2140));
            note(NOTE_GM107_CHK_GATE, self.rd32(0x406000));
            note(NOTE_GM107_CHK_XFER, self.rd32(0x409c00));
            note(NOTE_GM107_CHK_TPCMASK, self.rd32(0x41ac94));
            note(NOTE_GM107_CHK_SMDBGR, self.rd32(0x419e10));
            note(NOTE_GM107_PMC_END, self.rd32(0x200));
            // hwtest 10: PBDMA enable and the PBDMA -> runlist map nouveau reads from HW
            // (`engine/fifo/gk104.c:598-601`: `0x204` bit count, `0x2390 + i * 4`).
            note(NOTE_PBDMA_ENABLE, self.rd32(0x204));
            note(NOTE_PBDMA_MAP0, self.rd32(0x2390));
            note(NOTE_PBDMA_MAP1, self.rd32(0x2394));
        }
    }

    // hwtest 23: replay stock's exact golden bind->save sequence (generated table
    // in gm107_stock_replay.rs, FECS method pairs stripped: our fecs_bind/fecs_golden_save
    // own FECS). Kind 5 ops run our own flush_tlb of the golden PDB in place of
    // stock's 100cb8/100cbc pair. Returns the failed op index, None on success.
    const GM107_STOCK_REPLAY: bool = true;

    fn replay_stock_golden(&mut self) -> Option<u32> {
        for (i, op) in gm107_stock_replay::STOCK_GOLDEN_REPLAY.iter().enumerate() {
            match op.kind {
                0 => self.wr32(u64::from(op.reg), op.val),
                1 => {
                    let _ = self.rd32(u64::from(op.reg));
                }
                2 => {
                    // WAIT_GR_IDLE: poll 0x400700 == 0.
                    let mut spins = 0;
                    while self.rd32(0x40_0700) != 0 {
                        spins += 1;
                        if spins > 10_000 {
                            return Some(i as u32);
                        }
                    }
                }
                3 => {
                    // WAIT_FLUSH: poll op.reg == 0.
                    let mut spins = 0;
                    while self.rd32(u64::from(op.reg)) != 0 {
                        spins += 1;
                        if spins > 10_000 {
                            return Some(i as u32);
                        }
                    }
                }
                4 => {
                    // WAIT_TLB: poll until bit 15 is SET (stock reads 0x208000 here; nouveau
                    // gf100_vmm_invalidate waits for 0x100c80 & 0x8000 after queueing a flush).
                    let mut spins = 0;
                    while (self.rd32(u64::from(op.reg)) & 0x8000) == 0 {
                        spins += 1;
                        if spins > 10_000 {
                            return Some(i as u32);
                        }
                    }
                }
                5 => self.flush_tlb(self.golden_pdb),
                _ => {}
            }
        }
        None
    }

    /// Boots the GM107 PMU from the stashed image the way stock does (handoff/stock-pmu-boot.txt)
    /// and replays stock RM->PMU commands #1-11. Returns whether the PMU posted INIT and
    /// answered every command; `gm107_mclk_p0` needs that.
    fn boot_gm107_pmu(&mut self) -> bool {
        // The PMU's RM-filled "super surface" at VA 0x801e000 (0x9c000 B): its init overlay
        // reads the board-object groups from it, so it carries stock's contents
        // (`GM107_PMU_SURFACE_WORDS`); booted on zeros the die fell off the bus (hwtest 29e).
        const PMU_SURFACE_BYTES: u64 = GM107_PMU_SURFACE_BYTES;
        let Some(image) = gm107_pmu_image_ref() else {
            self.note_bringup(0x4747_0d10, 0xdead_0001);
            return false;
        };
        let img_phys = self.alloc_vram(0x1e000, 0x1000).unwrap_or(0);
        let args_phys = self.alloc_vram(PMU_SURFACE_BYTES, 0x1000).unwrap_or(0);
        let inst_phys = self.alloc_vram(0x1000, 0x1000).unwrap_or(0);
        if img_phys == 0 || args_phys == 0 || inst_phys == 0 {
            self.note_bringup(0x4747_0d10, 0xdead_0002);
            return false;
        }
        self.pramin_zero(args_phys, PMU_SURFACE_BYTES);
        for &(off, word) in GM107_PMU_SURFACE_WORDS.iter() {
            self.pramin_write32(args_phys + u64::from(off), word);
        }
        // +0x10600: the surface's own physical address (stock: 0x1_ff5c_6000, VRAM).
        self.pramin_write32(args_phys + 0x1_0600, args_phys as u32);
        self.pramin_write32(args_phys + 0x1_0604, (args_phys >> 32) as u32);
        self.pramin_zero(inst_phys, 0x1000);
        // Upload the image (0x1d700 B, little-endian words) through PRAMIN.
        {
            let mut i = 0usize;
            while i + 4 <= image.len() {
                self.pramin_write32(img_phys + u64::from(i as u32),
                    u32::from_le_bytes([image[i], image[i + 1], image[i + 2],
                        image[i + 3]]));
                i += 4;
            }
        }
        self.flush_bus();
        // PMU VA space: MMU v1 tree (Maxwell PDB words, aperture 0) mapping the
        // image at 0x8000000 and the args buffer at 0x801e000.
        let Some((pde, _)) = self.uvm_create_vas() else {
            self.note_bringup(0x4747_0d10, 0xdead_0003);
            return false;
        };
        if self.uvm_map_range(pde, pde, 0x800_0000, img_phys, 0x1e000,
            true).is_none() {
            self.note_bringup(0x4747_0d10, 0xdead_0004);
            return false;
        }
        if self.uvm_map_range(pde, pde, 0x801_e000, args_phys, PMU_SURFACE_BYTES,
            true).is_none() {
            self.note_bringup(0x4747_0d10, 0xdead_0005);
            return false;
        }
        // Instance block: PDB words (Maxwell form) at +0x200.
        let (pdb_lo, pdb_hi, limit_lo, limit_hi) = self.inst_pdb_words(pde);
        self.pramin_write32(inst_phys + 0x200, pdb_lo);
        self.pramin_write32(inst_phys + 0x204, pdb_hi);
        self.pramin_write32(inst_phys + 0x208, limit_lo);
        self.pramin_write32(inst_phys + 0x20c, limit_hi);
        self.flush_bus();
        // Boot sequence, verbatim from handoff/stock-pmu-boot.txt. The only value we
        // replace is the +0x480 instance binding: stock 0x7010c737 = bit 30 (valid) |
        // target 3 (noncoherent sysmem) | inst >> 12; ours is target 0 (VRAM).
        // Pre-boot state notes: stock reads ITFEN 0x10a048 = 4, 0x10a090 = 0x40 and
        // DMACTL 0x10a10c = 1 before its first bind (mmio-mmio2.txt line 270313-270884).
        // hwtest 29i: PMC_ENABLE and the PMU's own state as we find it (was it reset /
        // scrubbed? DMACTL bits 1/2 = IMEM/DMEM scrubbing, 0x10a100 = CPUCTL, +0x104 BOOTVEC).
        self.note_bringup(0x4747_0db8, self.rd32(0x00_0200));
        self.note_bringup(0x4747_0db9, self.rd32(0x10_a100));
        self.note_bringup(0x4747_0dba, self.rd32(0x10_a104));
        self.note_bringup(0x4747_0dbb, self.rd32(0x10_a040));
        self.note_bringup(0x4747_0dbc, self.rd32(0x10_a4c8));
        // hwtest 29j: reset the PMU falcon before every boot (nouveau gk104+ / nvgpu
        // pmu_enable_hw: PMC_ENABLE bit 13 = PWR off/on, then wait for IMEM/DMEM
        // scrubbing, DMACTL bits 1/2). 29i: without it the PMU kept the previous run's
        // state (CPUCTL 0x20) and sometimes trapped with an IMEM miss in its own trap
        // handler (EXCI 0x00a014c5).
        let pmc = self.rd32(0x00_0200);
        self.wr32(0x00_0200, pmc & !0x2000);
        let _ = self.rd32(0x00_0200);
        self.wr32(0x00_0200, pmc | 0x2000);
        let _ = self.rd32(0x00_0200);
        let mut scrub_spins = 0u32;
        while scrub_spins < 1_000_000 && self.rd32(0x10_a10c) & 0x6 != 0 {
            scrub_spins += 1;
        }
        self.note_bringup(0x4747_0dbd, scrub_spins);
        self.note_bringup(0x4747_0dbe, self.rd32(0x10_a100));
        self.note_bringup(0x4747_0dbf, self.rd32(0x10_a10c));
        self.note_bringup(0x4747_0d28, self.rd32(0x10_a048));
        self.note_bringup(0x4747_0d29, self.rd32(0x10_a090));
        self.note_bringup(0x4747_0d2a, self.rd32(0x10_a10c));
        // Stock first bind pass (mmio-mmio2.txt 270882-275606), verbatim: ITFEN ctx
        // enable, 0x090 bit 16, bind, 0x058 = 2, re-trigger, then the FBIF TRANSCFG
        // apertures 0x10a600..0x10a610 = 0, 0, 4, 5, 6. Our MC reset leaves the PMU
        // at its defaults, so without this pass the bootloader DMA through the
        // instance block raised EXTERR (hwtest 29a: IRQSTAT 0x21, DMA stuck 0x610).
        let inst_bind = 0x4000_0000 | (inst_phys >> 12) as u32;
        self.wr32(0x10_a048, self.rd32(0x10_a048) | 1);
        self.wr32(0x10_a090, self.rd32(0x10_a090) | 0x1_0000);
        self.wr32(0x10_a480, inst_bind);
        self.wr32(0x10_a200, 0x30e);
        let _ = self.rd32(0x10_a20c);
        self.wr32(0x10_a058, 2);
        self.wr32(0x10_a200, 0x30e);
        let _ = self.rd32(0x10_a20c);
        self.wr32(0x10_a004, 8);
        for (i, v) in [0u32, 0, 4, 5, 6].into_iter().enumerate() {
            self.wr32(0x10_a600 + 4 * i as u64, v);
        }
        // Stock's DMACTL is already 1 (require ctx) at boot; it never writes it,
        // so match the observed value if our reset left it clear.
        if self.rd32(0x10_a10c) & 1 == 0 {
            self.wr32(0x10_a10c, 1);
        }
        // Second (boot) pass, verbatim.
        self.wr32(0x07_0000, 1);
        self.wr32(0x10_a048, self.rd32(0x10_a048));
        self.wr32(0x10_a090, self.rd32(0x10_a090));
        self.wr32(0x10_a480, inst_bind);
        self.wr32(0x10_a200, 0x30e);
        let _ = self.rd32(0x10_a20c);
        self.wr32(0x10_a004, 8);
        let _ = self.rd32(0x02_1c04);
        let _ = self.rd32(0x10_a108);
        // DMEM 0x5fd0: init args (12 words, verbatim; args buffer VA at word 7).
        self.wr32(0x10_a1c0, 0x0100_5fd0);
        let init_args: [u32; 12] =
            [0x134f_d900, 0, 0, 0, 0, 0, 0, 0x0801_e000, 0, 0x2007_9500, 0, 0];
        for w in init_args {
            self.wr32(0x10_a1c4, w);
        }
        // DMEM 0: loader config (21 words, verbatim; [9] code VA 0x8000200,
        // [12] code size 0x260c, [16] data VA 0x8017f00, [18] data size 0x17c8,
        // [19] argc 1, [20] argv 0x5fd0).
        self.wr32(0x10_a1c0, 0x0100_0000);
        let loader: [u32; 21] = [
            0, 0, 0, 0, 0, 0, 0, 0, 0, 0x0800_0200, 0, 0, 0x260c, 0, 0, 0, 0x0801_7f00, 0,
            0x17c8, 1, 0x5fd0,
        ];
        for w in loader {
            self.wr32(0x10_a1c4, w);
        }
        // Bootloader IMEM DMA: base + two 256 B blocks (stock reads 0x612 = done).
        let _ = self.rd32(0x10_a118);
        self.wr32(0x10_a110, 0x7ffa2);
        let _ = self.rd32(0x10_a118);
        self.wr32(0x10_a114, 0x5e00);
        self.wr32(0x10_a11c, 0x5e00);
        self.wr32(0x10_a118, 0x610);
        let mut dma_spins = 0u32;
        while dma_spins < 100_000 && self.rd32(0x10_a118) & 0x2 == 0 {
            dma_spins += 1;
        }
        self.note_bringup(0x4747_0d19, self.rd32(0x10_a118));
        self.wr32(0x10_a114, 0x5f00);
        self.wr32(0x10_a11c, 0x5f00);
        self.wr32(0x10_a118, 0x610);
        self.wr32(0x10_a104, 0x5e00); // BOOTVEC
        self.wr32(0x10_a100, 2); // CPUCTL start
        // Stock writes these three right after the start, verbatim.
        self.wr32(0x10_a080, 0x0252_5889);
        self.wr32(0x10_aa74, 0xa42);
        self.wr32(0x10_aa70, 2);
        // Wait (bounded, ~0.5 s of MMIO reads) for the PMU INIT message: stock reads
        // MSGQ tail 0x10a4cc = 0x5780 after the boot (IRQSTAT 0x10a008 = 0x40) and
        // the PMU moves head 0x10a4c8 past it; ours read 0/0 before this test.
        let mut init_spins = 0u32;
        while init_spins < 500_000 && self.rd32(0x10_a4c8) == 0 {
            init_spins += 1;
        }
        self.note_bringup(0x4747_0d1a, init_spins);
        self.note_bringup(0x4747_0d1b, self.rd32(0x10_a008)); // IRQSTAT
        self.note_bringup(0x4747_0d1c, self.rd32(0x10_a108)); // falcon status
        self.note_bringup(0x4747_0d1d, self.rd32(0x10_a10c)); // DMACTL
        // hwtest 29h: small steps (29g's verbatim replay also re-clocked VRAM; dropped).
        // Stop if the PMU halted (CPUCTL bit 4) or never posted INIT. Otherwise ack INIT,
        // then send the first `GM107_PMU_CMD_STEPS` stock commands one at a time, each
        // waiting for a reply message; note each reply's status word (payload +4).
        const GM107_PMU_CMD_STEPS: usize = 11;
        let mut replayed = 0u32;
        let mut stuck_at = u32::MAX;
        if self.rd32(0x10_a100) & 0x10 != 0 || self.rd32(0x10_a4c8) == 0 {
            stuck_at = 0xdead_0010;
            // hwtest 29i: why did it trap (29g/29h6: halted in the trap handler 0x14c5
            // before INIT, 29f/h0/h1 fine)? ICD RREG idx 28 = EXCI (cause bits 23:20,
            // PC 19:0), 19 = EV, 24 = CSW, 25 = CCR, 27 = CTX.
            for (k, r) in [28u32, 19, 24, 25, 27].into_iter().enumerate() {
                self.wr32(0x10_a200, 0x0000_0008 | (r << 8));
                self.note_bringup(0x4747_0db0 + k as u32, self.rd32(0x10_a20c));
            }
        } else {
            self.wr32(0x10_a4cc, self.rd32(0x10_a4c8));
            self.wr32(0x10_a004, 0x40);
            for (i, &(q, entry, addr, payload)) in
                GM107_PMU_CMDS.iter().take(GM107_PMU_CMD_STEPS).enumerate()
            {
                self.wr32(0x10_a1c0, 0x0100_0000 | addr);
                for &w in payload.iter() {
                    self.wr32(0x10_a1c4, w);
                }
                let head_reg = 0x10_a4a0 + 4 * u64::from(q);
                let head = self.rd32(head_reg);
                self.wr32(0x10_a1c0, 0x0100_0000 | head);
                for w in entry {
                    self.wr32(0x10_a1c4, w);
                }
                self.wr32(head_reg, head + 0xc);
                let mut spins = 0u32;
                while spins < 500_000 && self.rd32(0x10_a4c8) == self.rd32(0x10_a4cc) {
                    spins += 1;
                }
                if spins >= 500_000 || self.rd32(0x10_a100) & 0x10 != 0 {
                    stuck_at = i as u32;
                    break;
                }
                self.wr32(0x10_a4cc, self.rd32(0x10_a4c8));
                self.wr32(0x10_a004, 0x40);
                self.wr32(0x10_a1c0, 0x0200_0000 | (addr + 4));
                self.note_bringup(0x4747_0da0 + i as u32, self.rd32(0x10_a1c4));
                replayed += 1;
            }
        }
        self.note_bringup(0x4747_0d90, replayed);
        self.note_bringup(0x4747_0d91, stuck_at);
        self.note_bringup(0x4747_0d92, self.rd32(0x10_a4c8)); // MSGQ head
        self.note_bringup(0x4747_0d93, self.rd32(0x10_a4cc)); // MSGQ tail
        self.note_bringup(0x4747_0d94, self.rd32(0x10_a4a0)); // CMDQ0 head
        self.note_bringup(0x4747_0d95, self.rd32(0x10_a4b0)); // CMDQ0 tail
        self.note_bringup(0x4747_0d96, self.rd32(0x10_a4a4)); // CMDQ1 head
        self.note_bringup(0x4747_0d97, self.rd32(0x10_a4b4)); // CMDQ1 tail
        self.note_bringup(0x4747_0d98, self.rd32(0x10_a008)); // IRQSTAT
        self.note_bringup(0x4747_0d99, self.rd32(0x10_a100)); // CPUCTL
        stuck_at == u32::MAX
    }

    /// Memory clock to P0 the way stock does it (mmio-mmio2.txt l.309736-310848): rewrite the
    /// FB config words with their current values, post command #27 (unit 0x02 register
    /// script at DMEM 0x5800) on PMU queue 0, wait until the PMU rewrites the script header
    /// (stock: word 1 0x1b -> 6), then write stock's new FB config words. Needs the PMU booted
    /// with commands #1-11 replied (`boot_gm107_pmu`). Every step is noted; nothing is written
    /// after the script unless the PMU reports what stock saw.
    fn gm107_mclk_p0(&mut self) -> bool {
        const FB_BEFORE: [(u64, u32); 6] = [
            (0x10_f468, 0x1005), (0x10_f420, 0x142), (0x10_f400, 0x1707),
            (0x10_f410, 0x3000_f707), (0x10_f440, 0x2244_4f10), (0x10_f444, 0x04cc_001f),
        ];
        const FB_AFTER: [(u64, u32); 6] = [
            (0x10_f468, 0x5_0050), (0x10_f420, 0x143), (0x10_f400, 0x170f),
            (0x10_f410, 0x3000_f507), (0x10_f440, 0x22f2_ff10), (0x10_f444, 0x04cc_003f),
        ];
        for (i, &(r, v)) in FB_BEFORE.iter().enumerate() {
            let cur = self.rd32(r);
            if cur != v {
                self.note_bringup(0x4747_0e00 + i as u32, cur);
                self.note_bringup(0x4747_0e0f, 0xbad0);
                return false;
            }
            self.wr32(r, v);
        }
        // Let the PMU go idle after commands #1-11 first (stock posts 15 more commands before
        // #27): both command queues consumed (tail == head), no message pending, then a short
        // settle. Posted right after #11s reply, the scripts header was overwritten before the
        // PMU took it (header word 1 read back 0x109, not 0x1b).
        let mut idle_spins = 0u32;
        while idle_spins < 1_000_000
            && (self.rd32(0x10_a4a0) != self.rd32(0x10_a4b0)
                || self.rd32(0x10_a4a4) != self.rd32(0x10_a4b4)
                || self.rd32(0x10_a4c8) != self.rd32(0x10_a4cc))
        {
            if self.rd32(0x10_a4c8) != self.rd32(0x10_a4cc) {
                self.wr32(0x10_a4cc, self.rd32(0x10_a4c8));
                self.wr32(0x10_a004, 0x40);
            }
            idle_spins += 1;
        }
        for _ in 0..100_000u32 {
            let _ = self.rd32(0x10_a100);
        }
        self.note_bringup(0x4747_0e13, idle_spins);
        self.wr32(0x10_a1c0, 0x0100_5800);
        for &w in GM107_MCLK_P0_SCRIPT.iter() {
            self.wr32(0x10_a1c4, w);
        }
        // The script must read back intact before it is posted.
        self.wr32(0x10_a1c0, 0x0200_5800);
        let mut bad_words = 0u32;
        for &w in GM107_MCLK_P0_SCRIPT.iter() {
            if self.rd32(0x10_a1c4) != w {
                bad_words += 1;
            }
        }
        self.note_bringup(0x4747_0e14, bad_words);
        if bad_words != 0 {
            self.note_bringup(0x4747_0e0f, 0xbad2);
            return false;
        }
        let head = self.rd32(0x10_a4a0);
        self.note_bringup(0x4747_0e10, head);
        self.wr32(0x10_a1c0, 0x0100_0000 | head);
        for w in [0x1b01_0c02u32, 0x100, 0x5800] {
            self.wr32(0x10_a1c4, w);
        }
        self.wr32(0x10_a4a0, head + 0xc);
        let mut spins = 0u32;
        let mut word1 = 0x1b;
        while spins < 5_000_000 {
            if self.rd32(0x10_a4c8) != self.rd32(0x10_a4cc) {
                self.wr32(0x10_a4cc, self.rd32(0x10_a4c8));
                self.wr32(0x10_a004, 0x40);
            }
            self.wr32(0x10_a1c0, 0x0200_5804);
            word1 = self.rd32(0x10_a1c4);
            if word1 != 0x1b || self.rd32(0x10_a100) & 0x10 != 0 {
                break;
            }
            spins += 1;
        }
        self.wr32(0x10_a1c0, 0x0200_5800);
        let hdr: [u32; 6] = core::array::from_fn(|_| self.rd32(0x10_a1c4));
        self.note_bringup(0x4747_0e11, spins);
        self.note_bringup(0x4747_0e12, self.rd32(0x10_a100));
        for (i, w) in hdr.iter().enumerate() {
            self.note_bringup(0x4747_0e20 + i as u32, *w);
        }
        if word1 != 6 {
            self.note_bringup(0x4747_0e0f, 0xbad1);
            return false;
        }
        for &(r, v) in FB_AFTER.iter() {
            self.wr32(r, v);
        }
        self.note_bringup(0x4747_0e0f, 0x600d);
        true
    }

    /// GM107 golden GR context. Replays the stashed GM10x GR netlist register lists
    /// (`sw_bundle_init` region 4, `sw_ctx_load` region 5, `sw_non_ctx_load` region 6,
    /// `sw_method_init` region 7) onto the bound scratch context and saves it with
    /// FECS method `0x09` (`_nv013582rm` mode 2, WFI_GOLDEN_SAVE), polling
    /// `CTXSW_MAILBOX(0)` (`0x409800`). GPC/TPC geometry is read from the hardware
    /// exactly as nouveau `gf100_gr_oneinit` does (GPC count `0x409604` bits 0-4;
    /// per-GPC TPC count `0x502608 + gpc*0x8000` low 8 bits), and the bind/save
    /// target is a real Maxwell V1 instance block (not `ctx_vram`). Returns whether
    /// the golden context was created.
    fn run_gm107_golden(&mut self, ctx_size: u64) -> bool {
        use nv_rs_core::gpu::{gr_golden, gr_netlist};
        const EMPTY_REGION: &[u8] = &[];
        let pci = self.pci;
        let note = |code: u32, value: u32| unsafe { nv_rs_bringup_note(pci, code, value) };

        let decoded_opt = gm107_netlist_ref();
        if decoded_opt.is_none() {
            note(NOTE_GM107_PREP, 1);
            return false;
        }
        let decoded = decoded_opt.unwrap();
        let parsed_opt = gr_netlist::Netlist::parse(
            decoded,
            gr_netlist::Limits { max_bytes: decoded.len(), max_regions: 4096 },
        ).ok();
        if parsed_opt.is_none() {
            note(NOTE_GM107_PREP, 2);
            return false;
        }
        let nl = parsed_opt.unwrap();
        let r4 = if let Some(r) = nl.get(4) { r.bytes } else { EMPTY_REGION };
        let r5 = if let Some(r) = nl.get(5) { r.bytes } else { EMPTY_REGION };
        let r6 = if let Some(r) = nl.get(6) { r.bytes } else { EMPTY_REGION };
        let r7 = if let Some(r) = nl.get(7) { r.bytes } else { EMPTY_REGION };

        // Hardware GPC/TPC geometry, matching nouveau gf100_gr_oneinit: GPC count
        // from `0x409604` bits 0-4, per-GPC TPC count from `GPC_UNIT(gpc, 0x2608)`
        // = `0x502608 + gpc*0x8000` low 8 bits.
        let gpc_count = (self.rd32(0x409604) & 0x1f) as u8;
        let mut counts = [0u8; 32];
        let mut total_tpcs = 0u32;
        let gpcs = (gpc_count as usize).min(32);
        for i in 0..gpcs {
            let tpc = (self.rd32(0x502608 + (i as u64) * 0x8000) & 0xff) as u8;
            counts[i] = tpc;
            total_tpcs += u32::from(tpc);
        }
        note(NOTE_GM107_GPC, u32::from(gpc_count));
        note(NOTE_GM107_TPC, total_tpcs);
        let regions = gr_golden::GoldenRegions {
            sw_bundle_init: r4,
            sw_ctx_load: r5,
            sw_method_init: r7,
            sw_veid_bundle_init: EMPTY_REGION,
            gpc_tpc_counts: counts,
            gpc_count,
            tpc_count: total_tpcs.min(255) as u8,
        };

        // Real Maxwell instance block (not ctx_vram): a V1 page directory mapping
        // the golden-context VA to ctx_vram, PDB at inst+0x200, GR-ctx (WFI) pointer
        // at inst+0x210/0x214 — the RAMINSTANCE layout nouveau uses for the golden
        // context. Bind/save that instance block.
        let vas = self.uvm_create_vas();
        if vas.is_none() {
            return false;
        }
        let (pde, _) = vas.unwrap();
        if self
            .uvm_map_range(pde, pde, GOLDEN_CTX_VA, self.gr_ctx_vram, ctx_size, true)
            .is_none()
        {
            return false;
        }
        // hwtest 20: allocate + zero the 3 global GR circular buffers and map them
        // into the golden PDE at the golden VAs. The GM107 path never ran the GV100
        // `setup_golden_instance_block` that sets `bundle_cb_phys`/`pagepool_phys`/
        // `attrib_cb_phys`, so `global_ctx_buffers_phys()` returned phys = 0 and the
        // per-channel map silently skipped every buffer.
        let bundle_bytes = u64::from(GOLDEN_BUNDLE_CB_SIZE);
        let attrib_bytes = u64::from(GOLDEN_ATTRIB_CB_SIZE).div_ceil(0x1000) * 0x1000;
        let bundle_phys = self.alloc_vram(bundle_bytes, 0x1000).unwrap_or(0);
        let pagepool_phys = self.alloc_vram(GOLDEN_PAGEPOOL_SIZE, 0x1000).unwrap_or(0);
        let attrib_phys = self.alloc_vram(attrib_bytes, 0x1000).unwrap_or(0);
        if bundle_phys == 0 || pagepool_phys == 0 || attrib_phys == 0 {
            return false;
        }
        self.pramin_zero(bundle_phys, bundle_bytes);
        self.pramin_zero(pagepool_phys, GOLDEN_PAGEPOOL_SIZE);
        self.pramin_zero(attrib_phys, attrib_bytes);
        self.bundle_cb_phys = bundle_phys;
        self.pagepool_phys = pagepool_phys;
        self.attrib_cb_phys = attrib_phys;
        if self
            .uvm_map_range(pde, pde, GOLDEN_BUNDLE_CB_VA, bundle_phys, bundle_bytes, true)
            .is_none()
        {
            return false;
        }
        if self
            .uvm_map_range(
                pde,
                pde,
                GOLDEN_PAGEPOOL_VA,
                pagepool_phys,
                GOLDEN_PAGEPOOL_SIZE,
                true,
            )
            .is_none()
        {
            return false;
        }
        if self
            .uvm_map_range(pde, pde, GOLDEN_ATTRIB_CB_VA, attrib_phys, attrib_bytes, true)
            .is_none()
        {
            return false;
        }
        // hwtest 25: per stock's per-channel ctx header, the CUDA channel's ctx carries
        // a 26-entry patch list (+0x10/14/18 = the CB commit with the channel's VAs)
        // and a priv access map (+0xa0 = 2, +0xa4/a8). Allocate + fill the patch buffer
        // (26 (reg,val) pairs; our CB VAs are the stock golden VAs now, so the values
        // match stock verbatim) and a zeroed 512 KiB priv access map (nvgpu
        // gm20b priv_access_map_size; stock's candidate pages are zero-filled). Both
        // are mapped into the channel VA space by the globals machinery.
        let patch_phys = self.alloc_vram(GOLDEN_PATCH_BUF_SIZE, 0x1000).unwrap_or(0);
        let priv_map_phys = self.alloc_vram(GOLDEN_PRIV_MAP_SIZE, 0x1000).unwrap_or(0);
        if patch_phys == 0 || priv_map_phys == 0 {
            return false;
        }
        self.pramin_zero(priv_map_phys, GOLDEN_PRIV_MAP_SIZE);
        // 29aj: the map is a whitelist (one bit per register word) of priv registers a
        // user pushbuffer may write through SET_FALCON04 firmware methods; a zero map makes
        // FECS bounce every such write to the host as a FIRMWARE_METHOD interrupt (29ai:
        // 0x400100 bit 19, trap 0x10510 / 0x419e10). Entries and fill rule copied from
        // nvgpu gm20b wl_addr_gm20b + gr_gk20a_init_access_map.
        const PRIV_WHITELIST: [u32; 30] = [
            0x404468, 0x418300, 0x418800, 0x418e00, 0x418e40, 0x418e44, 0x418e48, 0x418e4c,
            0x418e50, 0x418e58, 0x418e5c, 0x418e60, 0x418e64, 0x418e68, 0x418e6c, 0x418e70,
            0x418e74, 0x418e78, 0x418e7c, 0x418e80, 0x418e84, 0x418e88, 0x418e8c, 0x418e90,
            0x418e94, 0x419864, 0x419a04, 0x419a08, 0x419e10, 0x419f78,
        ];
        for addr in PRIV_WHITELIST {
            let map_bit = addr >> 2;
            let map_byte = map_bit >> 3;
            let word = priv_map_phys + u64::from(map_byte & !3);
            let x = self.pramin_read32(word) | (1 << ((map_byte % 4) * 8 + (map_bit & 7)));
            self.pramin_write32(word, x);
        }
        let bundle_base = (GOLDEN_BUNDLE_CB_VA >> 8) as u32;
        let pagepool_base = (GOLDEN_PAGEPOOL_VA >> 8) as u32;
        let attrib_base = (GOLDEN_ATTRIB_CB_VA >> 12) as u32;
        let patch_pairs: [(u32, u32); 26] = [
            (0x40800c, pagepool_base),
            (0x408010, 0x8000_0000),
            (0x419004, pagepool_base),
            (0x419008, 0),
            (0x4064cc, 0x8000_0000),
            (0x418e30, 0x8000_0000),
            (0x408004, bundle_base),
            (0x408008, 0x8000_0030),
            (0x418e24, bundle_base),
            (0x418e28, 0x8000_0030),
            (0x4064c8, 0x0180_02c0),
            (0x418810, 0x8000_0000 | attrib_base),
            (0x419848, 0x1000_0000 | attrib_base),
            (0x419c2c, 0x1000_0000 | attrib_base),
            (0x405830, 0x0aa0_1000),
            (0x4064c4, 0x0400_ffff),
            (0x5030c0, 0x1fe0),
            (0x5030f4, 0x0),
            (0x5030e4, 0x3000),
            (0x5030f8, 0x4fb0),
            (0x418ea0, 0x0aa0_1fe0),
            (0x5032c0, 0x1540),
            (0x5032f4, 0x2fd0),
            (0x5032e4, 0x2000),
            (0x5032f8, 0x97b0),
            (0x418ea4, 0x0715_1540),
        ];
        for (i, pair) in patch_pairs.iter().enumerate() {
            self.pramin_write32(patch_phys + i as u64 * 8, pair.0);
            self.pramin_write32(patch_phys + i as u64 * 8 + 4, pair.1);
        }
        self.patch_buf_phys = patch_phys;
        self.priv_map_phys = priv_map_phys;
        let inst_opt = self.alloc_vram(0x1000, 0x1000);
        if inst_opt.is_none() {
            return false;
        }
        let inst = inst_opt.unwrap();
        self.pramin_zero(inst, 0x1000);
        let (pdb_lo, pdb_hi, limit_lo, limit_hi) = self.inst_pdb_words(pde);
        self.pramin_write32(inst + 0x200, pdb_lo);
        self.pramin_write32(inst + 0x204, pdb_hi);
        self.pramin_write32(inst + 0x208, limit_lo);
        self.pramin_write32(inst + 0x20c, limit_hi);
        let wfi_lo = ((GOLDEN_CTX_VA as u32) & !0xfff) | 0x4;
        let wfi_hi = ((GOLDEN_CTX_VA >> 32) as u32) & 0xff;
        self.pramin_write32(inst + 0x210, wfi_lo);
        self.pramin_write32(inst + 0x214, wfi_hi);
        note(NOTE_GM107_INST, inst as u32);
        note(NOTE_GM107_PDE, pdb_lo);

        // Read back what FECS reads: the instance-block words and the PDE/PTE for
        // GOLDEN_CTX_VA, walked with the hardware big-page shift (hwtest 4: the die runs
        // 128 KiB big pages, so the MMU reads PDE index 0x20; the old hardcoded shift 16
        // filled 0x40 and FECS fetched an empty PDE and faulted).
        note(NOTE_GM107_RB_200, self.pramin_read32(inst + 0x200));
        note(NOTE_GM107_RB_204, self.pramin_read32(inst + 0x204));
        note(NOTE_GM107_RB_208, self.pramin_read32(inst + 0x208));
        note(NOTE_GM107_RB_20c, self.pramin_read32(inst + 0x20c));
        note(NOTE_GM107_RB_210, self.pramin_read32(inst + 0x210));
        note(NOTE_GM107_RB_214, self.pramin_read32(inst + 0x214));
        self.golden_pdb = pde;
        let gw = mmu_v1::walk_va(GOLDEN_CTX_VA, self.maxwell_big_page_shift()).ok();
        if gw.is_some() {
            let w = gw.unwrap();
            let pde_addr = pde + u64::from(w.pde_index) * 8;
            let pde_lo = self.pramin_read32(pde_addr);
            let pde_hi = self.pramin_read32(pde_addr + 4);
            note(NOTE_GM107_PDE_LO, pde_lo);
            note(NOTE_GM107_PDE_HI, pde_hi);
            let dec = mmu_v1::decode_pde_multi(u64::from(pde_lo) | (u64::from(pde_hi) << 32));
            if dec.addr_small != 0 {
                let pte_addr = dec.addr_small + u64::from(w.small_pte_index) * 8;
                note(NOTE_GM107_PTE_LO, self.pramin_read32(pte_addr));
                note(NOTE_GM107_PTE_HI, self.pramin_read32(pte_addr + 4));
            }
        }

        // Golden header word required before FECS method 0x09 (`_nv033210rm`).
        self.pramin_write32(self.gr_ctx_vram + 0x1c, 1);

        // Instrumented golden sequence (mirrors create_golden_gm107 step-for-step)
        // so the hardware test can see which step failed and the FECS mailbox/result
        // after the bind and after the save.
        let st = gr_golden::wait_gr_idle(self);
        note(NOTE_GM107_IDLE, st.0);
        note(NOTE_GM107_CPUCTL_IDLE, self.rd32(0x409100));
        if st != NvStatus::OK {
            return false;
        }
        let st = gr_golden::ctxsw_reset(self);
        note(NOTE_GM107_RESET, st.0);
        // FECS state entering the bind (after ctxsw_reset): CPUCTL/GPCCS halt state, the
        // current GR ctx pointer, and the MMU replayable-fault interrupt (bit 0x200).
        note(NOTE_GM107_CPUCTL_PRE, self.rd32(0x409100));
        note(NOTE_GM107_GPCCS_PRE, self.rd32(0x41a100));
        note(NOTE_GM107_CURCTX_PRE, self.rd32(0x409b00));
        note(NOTE_GM107_CURCTX_HI_PRE, self.rd32(0x409b04));
        if st != NvStatus::OK {
            return false;
        }
        // hwtest 22: start the golden-path BAR0 write log (dumped after the save).
        unsafe {
            let log = &mut *core::ptr::addr_of_mut!(GW_LOG);
            log.on = true;
            log.n = 0;
        }
        let st = gr_golden::fecs_bind(self, inst);
        note(NOTE_GM107_BIND, st.0);
        note(NOTE_GM107_BIND_MB0, self.rd32(0x409800));
        note(NOTE_GM107_BIND_RES, self.rd32(0x409804));
        // FECS state leaving the bind: did CPUCTL/GPCCS halt, did GR_CUR_CTX change, did a
        // fault fire?
        note(NOTE_GM107_CPUCTL_POST, self.rd32(0x409100));
        note(NOTE_GM107_GPCCS_POST, self.rd32(0x41a100));
        note(NOTE_GM107_CURCTX_POST, self.rd32(0x409b00));
        note(NOTE_GM107_CURCTX_HI_POST, self.rd32(0x409b04));
        if st != NvStatus::OK {
            // Maxwell MMU fault dump (nouveau gk104_fifo_fault): did a fault fire,
            // which units, and the VA/inst it faulted on. 0x100c80 also reveals the
            // big-page size (64K vs 128K).
            note(NOTE_GM107_FAULT_INTR, self.rd32(0x2100));
            note(NOTE_GM107_FAULT_MMUCTL, self.rd32(0x100c80));
            let fid = self.rd32(0x259c);
            note(NOTE_GM107_FAULT_UNITS, fid);
            for unit in 0u32..16 {
                if fid & (1u32 << unit) != 0 {
                    let fb = 0x2800 + unit * 0x10;
                    note(NOTE_GM107_FAULT_UNIT_BASE + unit * 4 + 0, self.rd32(fb as u64));
                    note(NOTE_GM107_FAULT_UNIT_BASE + unit * 4 + 1, self.rd32((fb + 4) as u64));
                    note(NOTE_GM107_FAULT_UNIT_BASE + unit * 4 + 2, self.rd32((fb + 8) as u64));
                    note(NOTE_GM107_FAULT_UNIT_BASE + unit * 4 + 3, self.rd32((fb + 0xc) as u64));
                }
            }
            return false;
        }
        if Self::GM107_STOCK_REPLAY {
            // hwtest 23: stock's exact golden sequence instead of our replay + CB block.
            let failed = self.replay_stock_golden();
            note(NOTE_GM107_REPLAY, failed.unwrap_or(0xffff_ffff));
            if failed.is_some() {
                // 29u: which GR unit stopped (exceptions now enabled as stock does).
                for (i, r) in [0x40_0100u64, 0x40_0108, 0x40_0700, 0x40_0118, 0x40_4000,
                    0x40_4600, 0x40_8030, 0x40_6018, 0x40_4490, 0x40_7020, 0x40_5840,
                    0x40_0704, 0x40_0708, 0x40_4004, 0x40_4008, 0x40_400c, 0x40_0200,
                    0x40_0204, 0x40_0208, 0x40_0710, 0x40_0714, 0x40_0718].iter().enumerate()
                {
                    note(0x4747_0e70 + i as u32, self.rd32(*r));
                }
                return false;
            }
        } else {
        let st = gr_golden::replay_init_lists_gm107(self, &regions, r6);
        note(NOTE_GM107_REPLAY, st.0);
        if st != NvStatus::OK {
            return false;
        }
        // hwtest 21: stock programs the GR CB registers directly over BAR0 between
        // the golden bind (method 3) and the golden save (method 9) so the saved image
        // carries them (handoff/stock-golden-cb-block.txt). Our VAs/sizes substituted
        // for the address-derived registers; stock non-address values kept verbatim
        // (same GM107 die). Without this the restored contexts see zero CB registers.
        let bundle_base = (GOLDEN_BUNDLE_CB_VA >> 8) as u32;
        let pagepool_base = (GOLDEN_PAGEPOOL_VA >> 8) as u32;
        let attrib_base = (GOLDEN_ATTRIB_CB_VA >> 12) as u32;
        let bundle_sz_word = 0x8000_0000 | (GOLDEN_BUNDLE_CB_SIZE >> 8);
        self.wr32(0x40_800c, pagepool_base);
        self.wr32(0x40_8010, 0x8000_0000);
        self.wr32(0x41_9004, pagepool_base);
        self.wr32(0x41_9008, 0);
        self.wr32(0x40_64cc, 0x8000_0000);
        self.wr32(0x41_8e30, 0x8000_0000);
        self.wr32(0x40_8004, bundle_base);
        self.wr32(0x40_8008, bundle_sz_word);
        self.wr32(0x41_8e24, bundle_base);
        self.wr32(0x41_8e28, bundle_sz_word);
        self.wr32(0x40_64c8, 0x0180_02c0);
        self.wr32(0x41_8810, 0x8000_0000 | attrib_base);
        self.wr32(0x41_9848, 0x1000_0000 | attrib_base);
        self.wr32(0x41_9c2c, 0x1000_0000 | attrib_base);
        self.wr32(0x40_5830, 0x0aa0_1000);
        self.wr32(0x40_64c4, 0x0400_ffff);
        // Per-TPC attrib/alpha registers (GPC-unit offsets, stock values).
        self.wr32(0x50_30c0, 0x1fe0);
        self.wr32(0x50_30f4, 0x0);
        self.wr32(0x50_30e4, 0x3000);
        self.wr32(0x50_30f8, 0x4fb0);
        self.wr32(0x41_8ea0, 0x0aa0_1fe0);
        self.wr32(0x50_32c0, 0x1540);
        self.wr32(0x50_32f4, 0x2fd0);
        self.wr32(0x50_32e4, 0x2000);
        self.wr32(0x50_32f8, 0x97b0);
        self.wr32(0x41_8ea4, 0x0715_1540);
        self.wr32(0x41_980c, 0x10);
        self.wr32(0x41_be08, 0x4);
        self.wr32(0x40_64c0, 0x8040_0280);
        self.wr32(0x40_5800, 0x0f80_01bf);
        // hwtest 21 note: read back the 16 core CB registers after the writes.
        for (slot, reg) in [
            0x40_800cu64, 0x40_8010u64, 0x41_9004u64, 0x41_9008u64,
            0x40_64ccu64, 0x41_8e30u64, 0x40_8004u64, 0x40_8008u64,
            0x41_8e24u64, 0x41_8e28u64, 0x40_64c8u64, 0x41_8810u64,
            0x41_9848u64, 0x41_9c2cu64, 0x40_5830u64, 0x40_64c4u64,
        ].iter().enumerate() {
            note(NOTE_CB_COMMIT_BASE + slot as u32, self.rd32(*reg));
        }
        }
        let st = gr_golden::fecs_golden_save(self, inst);
        note(NOTE_GM107_SAVE, st.0);
        note(NOTE_GM107_SAVE_MB0, self.rd32(0x409800));
        note(NOTE_GM107_SAVE_RES, self.rd32(0x409804));
        if st != NvStatus::OK {
            return false;
        }
        // 29ai: stock GR debug/config words (mmio-mmio2.txt l.303315/303316). Stock writes
        // them before the falcons load; written that early here the golden replay ICMD
        // stalls (29ac/29ad), so they go in after the golden save, before CUDA channels run.
        // At the 29ah hang these were the only GR differences left and GR never executed
        // the SET_REPORT_SEMAPHORE release.
        self.wr32(0x40_0080, 0x0030_03c2);
        self.wr32(0x40_0088, 0x0001_bfe7);
        note(0x4747_0e8f, self.rd32(0x40_0080));
        // hwtest 22: dump the golden-path write log to dmesg as
        // "GW <reg6hex> <val8hex>" lines for diffing against
        // handoff/stock-golden-commit.txt.
        unsafe {
            let log = &mut *core::ptr::addr_of_mut!(GW_LOG);
            log.on = false;
            let digits = b"0123456789abcdef";
            for i in 0..log.n.min(GW_LOG_CAP) {
                let (reg, val) = log.entries[i as usize];
                let mut line = [0u8; 24];
                line[0] = b'G';
                line[1] = b'W';
                line[2] = b' ';
                for k in 0..6 {
                    line[3 + k] = digits[((reg >> ((5 - k) * 4)) & 0xf) as usize];
                }
                line[9] = b' ';
                for k in 0..8 {
                    line[10 + k] = digits[((val >> ((7 - k) * 4)) & 0xf) as usize];
                }
                line[18] = b'\n';
                line[19] = 0;
                nv_rs_dmesg_line(line.as_ptr());
            }
            log.n = 0;
        }
        // `_nv033702rm` (GV100 create_golden step 6): unload the golden scratch context —
        // FECS bind (`0x03`) + save/unload (`0x01`) — then clear bit 31 of GR_CUR_CTX.
        // hwtest 5: without this FECS keeps the scratch context current and the host's
        // first real context switch never happens (hang). Expect status 0 and `0x409b00`
        // with bit 31 clear.
        let st = gr_golden::fecs_unload_ctx(self, inst);
        note(NOTE_GM107_UNLOAD, st.0);
        note(NOTE_GM107_UNLOAD_MB0, self.rd32(0x409800));
        note(NOTE_GM107_UNLOAD_CURCTX, self.rd32(0x409b00));
        if st != NvStatus::OK {
            return false;
        }
        // Step 7 as GV100 does: GR must be idle again before the host schedules real work.
        let st = gr_golden::wait_gr_idle(self);
        note(NOTE_GM107_IDLE_POST, st.0);
        if st != NvStatus::OK {
            return false;
        }
        // The GM107 GR-init tail (nouveau gm107_gr_init, its last writes after the
        // broadcast/geometry writes): GR FIFO access enable `0x400500`, the PGRAPH
        // interrupt disable trigger + enable, and the FECS host interrupt enable. hwtest 6:
        // `0x400500` was still 0, so GR never got FIFO access and the host never asked
        // FECS to load TSG 2. PFIFO `0x2140` is left at 0 - this bring-up polls.
        gr_golden::gr_init_tail_gm107(self);
        // Then leave the copy engines enabled. hwtest 7: `0x200` ended `0xf011312c` with
        // CE0 (bit 6) and GRCE (bit 21) in reset while stock has both on; GRCE shares
        // runlist 0 with GR and CUDA's GR TSG allocates its copy object on GRCE, so with
        // it in reset the runlist-0 scheduler never completes the TSG switch. Sequence is
        // nouveau's `nvkm_mc_reset` (clear the engine's bit, set it again, read back).
        gr_golden::mc_reset_engine(self, gr_golden::PMC_RESET_CE0);
        gr_golden::mc_reset_engine(self, gr_golden::PMC_RESET_GRCE);
        note(NOTE_GM107_PMC_GOLDEN, self.rd32(0x200));
        // Memory clock to P0 (opt-in `gm107_mclk=1`): boot the PMU, replay stock commands
        // #1-11, then stock's memory-clock script. A failure leaves the boot memory clock.
        unsafe extern "C" {
            fn nv_rs_gm107_mclk() -> u32;
        }
        if unsafe { nv_rs_gm107_mclk() } != 0 && self.boot_gm107_pmu() {
            let _ = self.gm107_mclk_p0();
        }
        true
    }

    /// Configures MIG hardware capability based on GPU architecture family:
    /// Ampere (`GA100`+), Hopper (`GH100`), Blackwell (`GB100`+) support MIG;
    /// Volta (`GV100`), Maxwell, Pascal remain hardware-faithfully disabled.
    #[allow(dead_code)]
    pub fn configure_mig_for_arch(&mut self, family: ArchFamily) {
        let supported = matches!(
            family,
            ArchFamily::Ampere
                | ArchFamily::Hopper
                | ArchFamily::Blackwell1
                | ArchFamily::Blackwell2
                | ArchFamily::Rubin
        );
        self.mig_mgr.hw_supported = supported;
        self.mig_mgr.static_info_ready = supported;
    }

    #[allow(dead_code)]
    pub fn mig_set_mode(&mut self, enable: bool) -> NvStatus {
        match self.mig_mgr.set_mig_mode(enable) {
            Ok(()) => NvStatus::OK,
            Err(code) => NvStatus(code),
        }
    }

    #[allow(dead_code)]
    pub fn mig_create_gpu_instance(
        &mut self,
        swizzle_id: u32,
        profile: MigGiProfile,
    ) -> Result<MigGpuInstance, NvStatus> {
        self.mig_mgr
            .create_gpu_instance(swizzle_id, profile)
            .map_err(NvStatus)
    }

    #[allow(dead_code)]
    pub fn mig_create_compute_instance(
        &mut self,
        gi_swizzle_id: u32,
        gpc_count: u8,
    ) -> Result<MigComputeInstance, NvStatus> {
        self.mig_mgr
            .create_compute_instance(gi_swizzle_id, gpc_count)
            .map_err(NvStatus)
    }

    #[allow(dead_code)]
    pub fn mig_get_partition(&self, swizzle_id: u32) -> Result<MigGpuInstance, NvStatus> {
        self.mig_mgr
            .get_partition_by_swizzle_id(swizzle_id)
            .map_err(NvStatus)
    }

    /// Dynamic PMU thermal/fan/power/P-state control loop tick:
    /// reads `NV_THERM_TEMP1_SENSOR_TSENSE(0)` (`0x20460`), evaluates `ThermalPolicyState`,
    /// updates `FanPolicyState` PWM curve, and steps `ClockPerfTable` P-state when throttling.
    #[inline(never)]
    pub fn pmu_control_tick(&mut self) -> (NvTemp, ThermalThrottleLevel, u8) {
        let raw = self.rd32(u64::from(NV_THERM_TEMP1_SENSOR_TSENSE_BASE));
        let temp = if (raw & 0x6000_0000) != 0 {
            NvTemp::from_tsense_raw(raw)
        } else {
            NvTemp::from_celsius(45)
        };
        let level = self.thermal_policy.evaluate(temp);
        self.last_throttle = level;
        let pct = self.fan_policy.curve_pct(
            temp,
            NvTemp::from_celsius(40),
            self.thermal_policy.target_temp,
        );
        self.fan_policy.current_pct = pct;
        let target_pstate = match level {
            ThermalThrottleLevel::Nominal => 0,
            ThermalThrottleLevel::AcousticCap | ThermalThrottleLevel::HardwareSlowdown => 2,
            ThermalThrottleLevel::EmergencyShutdown => 8,
        };
        let _ = self.clock_perf.set_pstate(target_pstate);
        (temp, level, pct)
    }

    /// `_nv058605rm` (`0x20802609`): serialize 0x38-byte power policy status.
    #[inline(never)]
    pub fn pmu_get_power_status(&self, out: &mut [u8; 0x38]) -> NvStatus {
        match self.power_policy.serialize_status_0x38(out) {
            Ok(()) => NvStatus::OK,
            Err(code) => NvStatus(code),
        }
    }

    /// `_nv058606rm` (`0x20802620`): apply 0x38-byte power policy control and latch 16B PMU RPC.
    #[inline(never)]
    pub fn pmu_apply_power_control(&mut self, inp: &[u8; 0x38]) -> NvStatus {
        match self.power_policy.apply_control_0x38(inp) {
            Ok(rpc) => {
                self.last_pmu_rpc = rpc;
                NvStatus::OK
            }
            Err(code) => NvStatus(code),
        }
    }

    /// `_nv058570rm` (`0x20802608`): return fan cooler control mode (`0=Auto, 1=Manual, 2=Unsupported`).
    pub const fn pmu_get_fan_mode(&self) -> u8 {
        self.fan_policy.mode as u8
    }

    /// `_nv058684rm` (`0x20802607`): validate single clock domain bit.
    pub const fn pmu_validate_clock_domain(&self, domain_bit: u32) -> NvStatus {
        match self.clock_perf.validate_single_domain(domain_bit) {
            Ok(()) => NvStatus::OK,
            Err(code) => NvStatus(code),
        }
    }

    /// `_nv058506rm` (`0x20802069`): read perf counter by index (`0..5`).
    #[allow(dead_code)]
    pub const fn pmu_get_perf_counter(&self, index: u32) -> Result<u32, NvStatus> {
        match self.clock_perf.get_perf_counter(index) {
            Ok(v) => Ok(v),
            Err(code) => Err(NvStatus(code)),
        }
    }

    /// Clears GV100 PGRAPH HWW / SM warp+global exception status registers matching
    /// 580.178.04 (`_nv032269rm` + `_nv032291rm`) so `NV_PGRAPH_INTR` bit 21 (`0x200000`)
    /// deasserts and FECS can preempt the faulting TSG cleanly.
    #[inline(never)]
    pub fn rc_clear_pgraph_exceptions(&mut self) {
        if !self.active || self.pci.is_null() {
            return;
        }
        // Clear FE / MEMFMT / SKED HWW ESRs (bit 30 = RESET, `_nv032269rm`).
        for reg in [0x40_4000u64, 0x40_4600, 0x40_4490] {
            let v = self.rd32(reg);
            self.wr32(reg, v | 0x4000_0000);
        }
        // Broadcast TPC (`0x419800`): GV100 SM0/SM1 HWW warp & global ESRs (`_nv032291rm`).
        // SM0/SM1 HWW_WARP_ESR (`+0x730` / `+0x7b0`) = 0;
        // SM0/SM1 HWW_GLOBAL_ESR (`+0x734` / `+0x7b4`) = W1C;
        // TPC SM_HWW_GLOBAL_ESR (`+0x614`) = W1C.
        self.wr32(0x41_9f30, 0);
        self.wr32(0x41_9fb0, 0);
        self.wr32(0x41_9f34, 0xffff_ffff);
        self.wr32(0x41_9fb4, 0xffff_ffff);
        self.wr32(0x41_9e14, 0xffff_ffff);
        // Broadcast GPC HWW ESRs (`_nv032269rm` / `_nv032296rm` / `_nv032287rm`).
        for reg in [0x41_8900u64, 0x41_8824, 0x41_9028] {
            let v = self.rd32(reg);
            self.wr32(reg, v | 0x4000_0000);
        }
        // Acknowledge PGRAPH_INTR and ensure PGRAPH_FIFO is enabled.
        for _ in 0..16 {
            let gr_intr = self.rd32(0x40_0100);
            if gr_intr == 0 {
                break;
            }
            self.wr32(0x40_0100, gr_intr);
            let ctl = self.rd32(0x40_0500);
            if (ctl & 1) == 0 {
                self.wr32(0x40_0500, ctl | 1);
            }
        }
        self.flush_bus();
    }

    /// Clears post-fault HUB/PFIFO/PGRAPH exception interrupts, resets stuck PGRAPH ctxsw
    /// state, preempts `runlist`, and drains PGRAPH back to idle.
    /// Returns `(gr_status_0x400700, fecs_ctx_0x409b00, eng_status_0x2640)`.
    #[inline(never)]
    pub fn rc_clear_engine_faults(&mut self, runlist: u32) -> (u32, u32, u32) {
        if !self.active || self.pci.is_null() {
            return (0, 0, 0);
        }
        let rl_bit = 1u32 << (runlist & 31);
        // 1. Disable scheduling on the faulting runlist (`0x2630`).
        let sched = self.rd32(SCHED_DISABLE_REG);
        self.wr32(SCHED_DISABLE_REG, sched | rl_bit);

        // 2. Cancel any remaining stalled replayable faults if HUB fault bit (bit 9) is asserted,
        //    and clear `NV_PFB_PRI_MMU_FAULT_STATUS` (`0x100e60` bit 31 = VALID_CLEAR).
        if (self.rd32(0x100) & 0x200) != 0 {
            for _ in 0..10_000 {
                if (self.rd32(0x10_0c80) & 0x00ff_0000) != 0 {
                    break;
                }
            }
            self.wr32(0x10_0cb8, 0);
            self.wr32(0x10_0cec, 0);
            // TRIGGER | ALL_VA | ALL_PDB | REPLAY_CANCEL_GLOBAL (4<<3) | SYS_MEMBAR | ACK_GLOBALLY
            self.wr32(0x10_0cbc, 0x8000_00e3);
            for _ in 0..10_000 {
                if (self.rd32(0x10_0c80) & 0x8000) != 0 {
                    break;
                }
            }
        }
        // `0x100e60` is the GV100 HUB MMU fault status; it does not exist on GM10x, where
        // touching it raises a PRI timeout (ringmaster 0x120058 bit 8, error 0xbadf1100 at
        // 0x122120) that is never acknowledged (claude hwtest 27b).
        let fstat = if self.arch_mode.is_maxwell() { 0 } else { self.rd32(0x10_0e60) };
        if fstat != 0 {
            self.wr32(0x10_0e60, 0x8000_0000);
        }
        self.rc_clear_pgraph_exceptions();

        // 3. Isolate the faulted engine in PFIFO (`_nv028316rm` -> `_nv028297rm`):
        //    mask `NV_PFIFO_INTR_EN_0` bit 28 (`0x2140`), trigger `0x2a30 + eng*4 = 0x100`,
        //    poll & W1C `0x259c`, then restore `0x2140`.
        let eng_reg = 0x2a30u64 + u64::from(runlist & 31) * 4;
        let saved_intr_en = self.rd32(0x2140);
        self.wr32(0x2140, saved_intr_en & 0xefff_ffff);
        self.wr32(eng_reg, 0x100);
        for _ in 0..10_000 {
            let fault_id = self.rd32(0x259c);
            if fault_id != 0 {
                self.wr32(0x259c, fault_id);
                break;
            }
            unsafe { nv_rs_os_busy_us(1) };
        }
        self.wr32(0x2140, saved_intr_en);

        // 4. Exact 580.178.04 `_nv033167rm` (`grHaltAndReset`): if PGRAPH is still busy
        //    or stuck on a faulted context, reset GR0 via `NV_PMC_ENABLE` bit 12 + re-run
        //    GR StateLoad (`_nv033298rm`) + PMU ACR FECS/GPCCS bootstrap (`_nv033633rm`)
        //    on the live runtime bring-up thread. Fall back to FECS ctxsw pulse if runtime
        //    reset is unavailable.
        if self.rd32(0x40_0700) != 0
            || (self.rd32(0x40_9b00) & 0x8000_0000) != 0
            || (self.rd32(0x2640) & 0x8000_0000) != 0
        {
            let reset_rc = unsafe { nv_rs_runtime_request_gr_reset(self.pci) };
            if reset_rc != 0 {
                for clk_reg in [0x40_988cu64, 0x41_a88c, 0x40_8a14] {
                    let v = self.rd32(clk_reg);
                    self.wr32(clk_reg, v | 0x10);
                    let _ = self.rd32(clk_reg);
                }
                self.wr32(0x40_9614, 0x70);
                unsafe { nv_rs_os_busy_us(10) };
                let _ = self.rd32(0x40_9614);
                self.wr32(0x40_9614, 0x770);
                unsafe { nv_rs_os_busy_us(10) };
                let _ = self.rd32(0x40_9614);
                for clk_reg in [0x40_988cu64, 0x41_a88c, 0x40_8a14] {
                    let v = self.rd32(clk_reg);
                    self.wr32(clk_reg, v & !0x10);
                    let _ = self.rd32(clk_reg);
                }
            }
            let cur_ctx = self.rd32(0x40_9b00);
            self.wr32(0x40_9b00, cur_ctx & 0x7fff_ffff);
            self.rc_clear_pgraph_exceptions();
        }

        // 5. Clear PFIFO engine fault state (`_nv028142rm`: `0x2a30 + eng*4 = 0`;
        //    `_nv028126rm` / `_nv028124rm`: `0x262c = 1 << runlist`), clear
        //    `NV_PFB_PRI_MMU_FAULT_STATUS` (`0x100e60`), and invalidate MMU TLB.
        self.wr32(eng_reg, 0);
        self.wr32(0x262c, rl_bit);
        if self.rd32(0x10_0e60) != 0 {
            self.wr32(0x10_0e60, 0x8000_0000);
        }
        self.wr32(MMU_INVALIDATE_PDB_REG, 0);
        self.wr32(MMU_INVALIDATE_UPPER_REG, 0);
        // Global HUB + GPC TLB invalidate + REPLAY_START_ACK_ALL so replayable faults
        // are un-cancelled and all TLB entries are flushed.
        self.wr32(MMU_INVALIDATE_REG, 0x8000_00d3);
        for _ in 0..10_000 {
            if self.rd32(MMU_INVALIDATE_REG) & 0x8000_0000 == 0 {
                break;
            }
        }
        self.wr32(MMU_INVALIDATE_REG, 0x8000_00c3);
        for _ in 0..10_000 {
            if self.rd32(MMU_INVALIDATE_REG) & 0x8000_0000 == 0 {
                break;
            }
        }
        self.flush_bus();
        self.arm_pgraph_irq();

        // 6. Preempt the runlist (`0x2638`) and re-enable scheduling (`0x2630`).
        self.wr32(RUNLIST_PREEMPT_REG, rl_bit);
        for _ in 0..50_000 {
            if (self.rd32(RUNLIST_PREEMPT_REG) & rl_bit) == 0 {
                break;
            }
            unsafe { nv_rs_os_busy_us(1) };
        }
        let sched = self.rd32(SCHED_DISABLE_REG);
        self.wr32(SCHED_DISABLE_REG, sched & !rl_bit);

        // 5. Acknowledge PFIFO runlist and top-level PFIFO interrupts.
        let rl_evt = self.rd32(0x2a00);
        if rl_evt != 0 {
            self.wr32(0x2a00, rl_evt);
        }
        let fifo = self.rd32(0x2100);
        if (fifo & 1) != 0 {
            let _ = self.rd32(0x252c);
        }
        let fifo_w1c = fifo & !0x4000_0000;
        if fifo_w1c != 0 {
            self.wr32(0x2100, fifo_w1c);
        }
        self.flush_bus();
        let _ = nv_rs_core::gpu::gr_golden::wait_gr_idle(self);
        (
            self.rd32(0x40_0700),
            self.rd32(0x40_9b00),
            self.rd32(0x2640),
        )
    }

    /// hwtest 13: read back the MMU v1 walk for one channel's GPFIFO VA, from that channel's
    /// own PDB (RAMFC `+0x200/+0x204`), the same way `uvm_map_range` writes it: PDE index, raw
    /// PDE entry, small-PT address, raw PTE entry, and whether the PDE points at a small PT at
    /// all. A GP_BASE VA that is not mapped is the remaining candidate for PBDMA0 not fetching.
    #[inline(never)]
    fn note_pt_walk(&mut self, base: u32, pde3: u64, va: u64) {
        let walk = mmu_v1::walk_va(va, self.maxwell_big_page_shift()).ok();
        if let Some(walk) = walk {
            let pde_addr = pde3 + u64::from(walk.pde_index) * 8;
            let raw_pde = u64::from(self.pramin_read32(pde_addr))
                | (u64::from(self.pramin_read32(pde_addr + 4)) << 32);
            let dec = mmu_v1::decode_pde_multi(raw_pde);
            let mapped = dec.aperture_small == mmu_v1::PdeAperture::VideoMemory
                && dec.addr_small != 0;
            self.note_bringup(base, walk.pde_index);
            self.note_bringup(base + 1, raw_pde as u32);
            self.note_bringup(base + 2, (raw_pde >> 32) as u32);
            self.note_bringup(base + 3, dec.addr_small as u32);
            let pte_addr = dec.addr_small + u64::from(walk.small_pte_index) * 8;
            self.note_bringup(base + 4, self.pramin_read32(pte_addr));
            self.note_bringup(base + 5, self.pramin_read32(pte_addr + 4));
            self.note_bringup(base + 6, if mapped { 1 } else { 0 });
        }
    }

    /// Services pending PFIFO runlist events (`0x2a00`, `_nv028258rm`) and PGRAPH
    /// interrupts/SW methods (`0x400100`, `_nv032696rm` -> `_nv031677rm`:
    /// `0x023c` `_nv033593rm`, `0x0238` `_nv033606rm`, `0x0250` `_nv033585rm`).
    #[inline(never)]
    pub fn service_interrupts(&mut self) {
        if !self.active || self.pci.is_null() {
            return;
        }
        // hwtest 8: the host spins here while `cuCtxCreate` waits for the context to load, so
        // this note holds the last CCSR(2) seen during the wait.
        self.note_bringup(NOTE_CCSR_IN_WAIT, self.rd32(CCSR_CH2_STATUS));
        // hwtest 12: Maxwell has no doorbell (`0x810090` is Volta usermode) — the host only
        // learns of new work from GP_PUT in the channel's USERD. Nouveau keeps one shared
        // USERD block per FIFO (`gk104.c:649-656`: `nr * 0x200` bytes, BAR1-mapped) and
        // advertises it as `0x2254 = 0x10000000 | user.bar.offset >> 12` (`gk104.c:687`),
        // with RAMFC `+0x08/+0x0c = user.mem addr + chid * 0x200` (`gpfifogk104.c:312-324`).
        // Note both ends for chid 2: what RAMFC tells the GPU, and what the host reaches
        // through BAR1. If they differ, CUDA's GP_PUT never reaches the USERD the GPU waits
        // on and runlist 0 has no work.
        let bar1_base = self.rd32(0x2254);
        self.note_bringup(NOTE_PFIFO_BAR1_BASE, bar1_base);
        let inst2 = self.chid_inst[2];
        if inst2 != 0 {
            self.note_bringup(
                NOTE_CH2_RAMFC_USERD_LO,
                self.pramin_read32(inst2 + 0x08),
            );
            self.note_bringup(
                NOTE_CH2_RAMFC_USERD_HI,
                self.pramin_read32(inst2 + 0x0c),
            );
            self.note_bringup(
                NOTE_CH2_RAMFC_GPBASE_LO,
                self.pramin_read32(inst2 + 0x48),
            );
            self.note_bringup(
                NOTE_CH2_RAMFC_GPBASE_HI,
                self.pramin_read32(inst2 + 0x4c),
            );
            // The USERD the host reaches: BAR1 offset from `0x2254` (bit 28 is the valid flag)
            // plus the channel's 0x200 slot. Our `0x2254` is `0x10000000` (offset 0), which is
            // the identity window, so the slot reads as the VRAM address `chid * 0x200`.
            let host_userd = ((u64::from(bar1_base & 0x0fff_ffff)) << 12) + 2 * 0x200;
            self.note_bringup(NOTE_CH2_HOST_USERD, host_userd as u32);
            self.note_bringup(
                NOTE_CH2_USERD_GPGET,
                self.pramin_read32(host_userd + 0x88),
            );
            self.note_bringup(
                NOTE_CH2_USERD_GPPUT,
                self.pramin_read32(host_userd + 0x8c),
            );
        }
        // hwtest 13 task 1: chid 0 is the channel PBDMA0 holds (USERD 0 = 0 * 0x200). Dump its
        // whole RAMFC block so it can be diffed word by word against nouveau's
        // `gk104_chan_ramfc_write` (`gpfifogk104.c:312-338`), which writes +0x08/+0x0c =
        // usermem, +0x10 = 0xface, +0x30 = 0xfffff902, +0x48/+0x4c = ioffset, +0x84 = 0x20400000,
        // +0x94 = 0x30000001, +0x9c = 0x100, +0xac = 0x1f, +0xb8 = 0xf8000000, +0xe8 = chid,
        // +0xf8 = 0x10003080 (runlist timeslice, enable bit 28) and +0xfc = 0x10000010 (PB
        // timeslice, enable bit 28).
        let inst0 = self.chid_inst[0];
        if inst0 != 0 {
            for i in 0..64 {
                self.note_bringup(
                    NOTE_CH0_RAMFC_BASE + i as u32,
                    self.pramin_read32(inst0 + i as u64 * 4),
                );
            }
            // hwtest 27: explicit hang-time readback of RAMFC +0x84 for chid 0 (did
            // the channel_alloc gate stick?).
            self.note_bringup(NOTE_RAMFC_84_HANG, self.pramin_read32(inst0 + 0x84));
        }
        for s in 0..8 {
            self.wr32(0x41_a200, 0x0000_1508);
            self.note_bringup(NOTE_GPCCS_PC_ICD + s as u32, self.rd32(0x41_a20c));
        }
        let fifo = self.rd32(0x2100);
        if (fifo & 0x4000_0000) != 0 {
            let rl_evt = self.rd32(0x2a00);
            if rl_evt != 0 {
                self.wr32(0x2a00, rl_evt);
            }
        }
        if (fifo & !0x4000_0000) != 0 {
            self.clear_pfifo_pbdma_intrs();
        }
        for _ in 0..64 {
            let gr_intr = self.rd32(0x40_0100);
            if gr_intr == 0 {
                break;
            }
            if (gr_intr & 0x10) != 0 {
                let trap_addr = self.rd32(0x40_0704);
                let trap_data = self.rd32(0x40_0708);
                let method = trap_addr & 0x3ffc;
                let ctl = self.rd32(0x40_0500);
                self.wr32(0x40_0500, ctl | 0x1_0000);
                match method {
                    // NVC3C0_SET_RESERVED_SW_METHOD07 (`_nv033593rm`, slot +0xb70)
                    0x023c => match trap_data & 3 {
                        1 => {
                            let v = self.rd32(0x40_7024);
                            self.wr32(0x40_7024, v & !0x0200_0000);
                        }
                        2 => {
                            let v = self.rd32(0x40_7024);
                            self.wr32(0x40_7024, v | 0x0200_0000);
                        }
                        _ => {}
                    },
                    // NVC3C0_SET_RESERVED_SW_METHOD06 (`_nv033606rm`, slot +0xb60)
                    0x0238 => {
                        let mut v = self.rd32(0x41_9bf0);
                        if (trap_data & 2) != 0 {
                            v |= 0x20;
                        } else {
                            v &= !0x20;
                        }
                        if (trap_data & 4) != 0 {
                            v |= 0x400;
                        } else {
                            v &= !0x400;
                        }
                        self.wr32(0x41_9bf0, v);
                    }
                    // NVC3C0_SET_RESERVED_SW_METHOD12 (`_nv033585rm`, slot +0xb78)
                    0x0250 => {
                        let v = self.rd32(0x41_9bf0);
                        let next = if (trap_data & 1) != 0 {
                            v | 0x1000_0000
                        } else {
                            v & !0x1000_0000
                        };
                        self.wr32(0x41_9bf0, next);
                    }
                    _ => {}
                }
                self.wr32(0x40_0100, 0x10);
            }
            let other = gr_intr & !0x10;
            if other != 0 {
                self.wr32(0x40_0100, other);
            }
            let ctl = self.rd32(0x40_0500);
            if (ctl & 1) == 0 {
                self.wr32(0x40_0500, ctl | 1);
            }
        }
    }
}

impl nv_rs_core::gpu::gr_golden::Io for LiveEngine {
    fn read32(&mut self, offset: u32) -> u32 {
        self.rd32(u64::from(offset))
    }
    fn write32(&mut self, offset: u32, value: u32) {
        self.wr32(u64::from(offset), value);
    }
    fn delay_us(&mut self, microseconds: u32) {
        unsafe { nv_rs_os_busy_us(microseconds) };
    }
}

impl RegisterIo for LiveEngine {
    fn read32(&mut self, offset: u32) -> Result<u32, NvStatus> {
        Ok(self.rd32(u64::from(offset)))
    }
    fn write32(&mut self, offset: u32, value: u32) -> Result<(), NvStatus> {
        self.wr32(u64::from(offset), value);
        Ok(())
    }
}

impl Engine for LiveEngine {
    fn present(&self, gpu: u32) -> bool {
        self.active && self.gpu_id == gpu
    }

    fn kernel_ids(&mut self, _gpu: u32) -> KernelIds {
        KernelIds {
            channel_blocks: 0,
            groups: 0,
            channels: self.num_channels,
        }
    }

    fn engine_runlist(&mut self, _gpu: u32, engine: u32) -> Option<u32> {
        // GM107 (BOOT0 arch 0x110) PTOP device-info table, [O] read on a Tesla M10 die:
        // - Runlist 0: GR0 (0x01), CE2/GRCE (0x0b)
        // - Runlist 1: NVDEC (0x13), runlist 2: NVENC (0x1b), runlist 3: SEC (0x26)
        // - Runlist 4: CE0 (0x09). There is no CE1.
        if (self.rd32(0) >> 20) & 0x1f0 == 0x110 {
            return match engine {
                1 | 0x0b => Some(0),
                9 => Some(4),
                0x13 => Some(1),
                0x1b => Some(2),
                0x26 => Some(3),
                _ => None,
            };
        }
        // GV100 PTOP device-info table (BAR0 0x22700, verified on physical 0000:b3:00.0):
        // - Runlist 0: GR0 (0x01), CE0 (0x09), CE1 (0x0a)
        // - Runlist 1: NVDEC0 (0x13)
        // - Runlist 2: NVENC0 (0x1b)
        // - Runlist 3: SEC2 (0x26)
        // - Runlist 4: NVENC1 (0x1c)
        // - Runlist 5: NVENC2 (0x1d)
        // - Runlists 6..=12: CE2..CE8 (0x0b..=0x11)
        match engine {
            1 | 9 | 10 => Some(0),
            11..=17 => Some(engine - 5),
            0x13 => Some(1),
            0x1b => Some(2),
            0x26 => Some(3),
            0x1c => Some(4),
            0x1d => Some(5),
            _ => None,
        }
    }

    fn ramfc_policy(&mut self, _gpu: u32) -> RamfcPolicy {
        RamfcPolicy {
            flag_3f9: false,
            engine_mode_84c: Some(2),
            subdevice: 0,
        }
    }

    fn timestamp(&mut self, _gpu: u32) -> [u32; 2] {
        for _ in 0..8 {
            let hi1 = self.rd32(TIMER_HI_REG);
            let lo = self.rd32(TIMER_LO_REG);
            let hi2 = self.rd32(TIMER_HI_REG);
            if hi1 == hi2 {
                return [hi1, lo];
            }
        }
        [self.rd32(TIMER_HI_REG), self.rd32(TIMER_LO_REG)]
    }

    fn dummy_page(&mut self, _gpu: u32) -> Option<u64> {
        (self.dummy_page != 0).then_some(self.dummy_page)
    }

    fn default_page_dir(&mut self, _gpu: u32) -> Option<u64> {
        self.ensure_rm_default_pdb()
    }

    fn map_default_sysmem(
        &mut self,
        _gpu: u32,
        va: u64,
        os_token: u64,
        start_page: u64,
        page_count: u64,
    ) -> NvStatus {
        if self
            .map_rm_default_sysmem(va, os_token, start_page, page_count)
            .is_some()
        {
            status::OK
        } else {
            status::NO_MEMORY
        }
    }

    fn map_default_vram(
        &mut self,
        _gpu: u32,
        va: u64,
        vram_phys: u64,
        size: u64,
        pte_kind: u8,
    ) -> NvStatus {
        if self
            .map_rm_default_vram(va, vram_phys, size, pte_kind)
            .is_some()
        {
            status::OK
        } else {
            status::NO_MEMORY
        }
    }

    fn method_buffers_alloc(
        &mut self,
        _gpu: u32,
        _group: u32,
    ) -> Result<[u64; RUNQUEUES], NvStatus> {
        let b0 = self.alloc_vram(0x1000, 0x1000).ok_or(status::NO_MEMORY)?;
        let b1 = self.alloc_vram(0x1000, 0x1000).ok_or(status::NO_MEMORY)?;
        self.pramin_zero(b0, 0x1000);
        self.pramin_zero(b1, 0x1000);
        Ok([b0, b1])
    }

    fn method_buffers_free(&mut self, _gpu: u32, group: u32) {
        for slot in self.tsg_gr_ctxs.iter_mut() {
            if slot.active && slot.group_id == group {
                slot.active = false;
            }
        }
    }

    fn instance_alloc(&mut self, _gpu: u32, _channel: u32) -> Result<Instance, NvStatus> {
        let addr = self.alloc_vram(0x1000, 0x1000).ok_or(status::NO_MEMORY)?;
        self.pramin_zero(addr, 0x1000);
        self.flush_bus();
        Ok(Instance {
            address: addr,
            aperture: Aperture::Video,
        })
    }

    fn instance_free(&mut self, _gpu: u32, _channel: u32, _instance: Instance) {}

    fn instance_begin(&mut self, _gpu: u32, _instance: Instance, _phase: Phase) -> NvStatus {
        if self.pramin_depth == 0 {
            self.saved_pramin = self.rd32(PRAMIN_WIN_REG);
        }
        self.pramin_depth += 1;
        status::OK
    }

    fn instance_end(&mut self, _gpu: u32, _instance: Instance, _phase: Phase) {
        self.flush_bus();
        self.pramin_depth = self.pramin_depth.saturating_sub(1);
        if self.pramin_depth == 0 {
            self.wr32(PRAMIN_WIN_REG, self.saved_pramin);
        }
    }

    fn instance_zero(
        &mut self,
        _gpu: u32,
        instance: Instance,
        offset: u32,
        bytes: u32,
    ) -> NvStatus {
        self.pramin_zero(instance.address + u64::from(offset), u64::from(bytes));
        status::OK
    }

    fn instance_write(&mut self, _gpu: u32, instance: Instance, words: &[(u32, u32)]) -> NvStatus {
        for &(offset, val) in words {
            self.pramin_write32(instance.address + u64::from(offset), val);
        }
        status::OK
    }

    fn instance_write64(
        &mut self,
        _gpu: u32,
        instance: Instance,
        offset: u32,
        value: u64,
    ) -> NvStatus {
        let base = instance.address + u64::from(offset);
        self.pramin_write32(base, value as u32);
        self.pramin_write32(base + 4, (value >> 32) as u32);
        status::OK
    }

    fn instance_flush(&mut self, _gpu: u32, _instance: Instance) {
        self.flush_bus();
    }

    fn instance_modify(
        &mut self,
        _gpu: u32,
        instance: Instance,
        offset: u32,
        clear: u32,
        set: u32,
    ) -> NvStatus {
        let addr = instance.address + u64::from(offset);
        let cur = self.pramin_read32(addr);
        self.pramin_write32(addr, (cur & !clear) | set);
        status::OK
    }

    fn userd_clear(&mut self, _gpu: u32, address: u64, bytes: u32) -> NvStatus {
        self.pramin_zero(address, u64::from(bytes));
        self.flush_bus();
        status::OK
    }

    fn bind(&mut self, _gpu: u32, channel: u32, word: u32) -> NvStatus {
        self.record_channel(channel);
        self.wr32(CCSR_BASE + 8 * u64::from(channel), word);
        status::OK
    }

    fn enable(&mut self, _gpu: u32, channel: u32) -> NvStatus {
        self.record_channel(channel);
        let reg = CCSR_BASE + 4 + 8 * u64::from(channel);
        let cur = self.rd32(reg);
        if self.arch_mode.is_legacy_8b_runlist() {
            self.exec_legacy_mmio(legacy_fifo::ccsr_enable_mmio(channel, cur));
            // hwtest 8: which channel was enabled, the exact word written, and the read-back.
            self.note_bringup(NOTE_CCSR_EN_CHID, channel);
            self.note_bringup(
                NOTE_CCSR_EN_WRITTEN,
                cur | legacy_fifo::NV_PCCSR_CHANNEL_ENABLE_SET,
            );
            self.note_bringup(NOTE_CCSR_EN_STATUS, self.rd32(reg));
        } else {
            self.wr32(reg, cur | 0x400);
        }
        let _ = self.rd32(reg);
        status::OK
    }

    fn disable(&mut self, _gpu: u32, channel: u32) -> NvStatus {
        let reg = CCSR_BASE + 4 + 8 * u64::from(channel);
        let cur = self.rd32(reg);
        if self.arch_mode.is_legacy_8b_runlist() {
            self.exec_legacy_mmio(legacy_fifo::ccsr_disable_mmio(channel, cur));
        } else {
            self.wr32(reg, cur | 0x800);
        }
        status::OK
    }

    fn channel_idle(&mut self, _gpu: u32, _channel: u32) {}

    fn unbind(&mut self, _gpu: u32, channel: u32) -> NvStatus {
        if self.arch_mode.is_legacy_8b_runlist() {
            self.exec_legacy_mmio(legacy_fifo::ccsr_unbind_mmio(channel));
        } else {
            self.wr32(CCSR_BASE + 8 * u64::from(channel), 0);
        }
        if self.rd32(0x2100) != 0 {
            self.clear_pfifo_pbdma_intrs();
        }
        status::OK
    }

    fn channel_status(&mut self, _gpu: u32, channel: u32) -> u32 {
        self.rd32(CCSR_BASE + 4 + 8 * u64::from(channel))
    }

    fn bus_flush(&mut self, _gpu: u32) {
        self.flush_bus();
    }

    fn runlist_flush(&mut self, _gpu: u32) {
        let _ = self.rd32(0x2100);
    }

    fn runlist_begin(&mut self, gpu: u32, runlist: u32) -> NvStatus {
        if (runlist as usize) >= MAX_RUNLISTS {
            return status::INVALID_ARGUMENT;
        }
        self.runlist_active = runlist;
        self.runlist_write_pos = 0;
        self.runlist_entries = 0;
        let rl = runlist as usize;
        if self.scrub_ce.active && runlist == SCRUB_RUNLIST {
            if let Ok(words) =
                nv_rs_core::fifo::single_channel_runlist(nv_rs_core::fifo::RunlistChannel {
                    tsg: SCRUB_TSG,
                    channel: SCRUB_CHID,
                    runqueue: 0,
                    instance_address: self.scrub_ce.inst_vram,
                    instance_aperture: Aperture::Video,
                    userd_address: self.scrub_ce.userd_vram,
                    userd_aperture: Aperture::Video,
                    timeslice_scale: 3,
                    timeslice_timeout: 0x80,
                })
            {
                let _ = self.runlist_group(gpu, [words[0], words[1], words[2], words[3]]);
                let _ = self.runlist_channel(gpu, [words[4], words[5], words[6], words[7]]);
            }
        }
        // hwtest 9: one TSG header per RM channel group (nouveau `gk110_runl_insert_cgrp` /
        // `gk104_runl_commit`): the header carries that group's own id and its channel count,
        // followed by that group's channel entries. `single_channel_runlist` hardcodes
        // `words[1] = 1`, so the old loop submitted a group of N channels as N single-channel
        // groups. Volta/GSP keep the old per-channel shape (unchanged, it works there).
        let n = usize::min(self.uvm_rl_entries[rl].len(), 64);
        self.note_bringup(NOTE_RL0_N, n as u32);
        self.note_bringup(
            NOTE_RL0_BRANCH,
            if self.arch_mode.is_legacy_8b_runlist() { 1 } else { 2 },
        );
        if self.arch_mode.is_legacy_8b_runlist() {
            let mut emitted = 0u64;
            while (emitted.count_ones() as usize) < n {
                let mut first = 0usize;
                while first < n && (emitted >> first) & 1 != 0 {
                    first += 1;
                }
                let group_tsg = self.uvm_rl_entries[rl].as_slice()[first].0;
                let mut size = 0usize;
                for j in 0..n {
                    if (emitted >> j) & 1 == 0
                        && self.uvm_rl_entries[rl].as_slice()[j].0 == group_tsg
                    {
                        size += 1;
                    }
                }
                let mut header_written = false;
                for j in 0..n {
                    if (emitted >> j) & 1 != 0 {
                        continue;
                    }
                    if self.uvm_rl_entries[rl].as_slice()[j].0 != group_tsg {
                        continue;
                    }
                    emitted |= 1u64 << j;
                    let (tsg, ch, inst, userd) = self.uvm_rl_entries[rl].as_slice()[j];
                    // hwtest 9: which RM group (TSG id) each chid belongs to.
                    self.note_bringup(
                        NOTE_RL_CH_GROUP_BASE + (u32::from(ch) & 0x1f),
                        u32::from(tsg),
                    );
                    if let Ok(words) =
                        nv_rs_core::fifo::single_channel_runlist(nv_rs_core::fifo::RunlistChannel {
                            tsg,
                            channel: ch,
                            runqueue: 0,
                            instance_address: inst,
                            instance_aperture: Aperture::Video,
                            userd_address: userd,
                            userd_aperture: Aperture::SystemCoherent,
                            timeslice_scale: 3,
                            timeslice_timeout: 0x80,
                        })
                    {
                        if !header_written {
                            let header = [
                                words[0],
                                (size as u32) & 0x3f,
                                words[2],
                                words[3],
                            ];
                            let _ = self.runlist_group(gpu, header);
                            header_written = true;
                        }
                        let _ = self.runlist_channel(
                            gpu,
                            [words[4], words[5], words[6], words[7]],
                        );
                    }
                }
            }
        } else {
            for i in 0..n {
                let (tsg, ch, inst, userd) = self.uvm_rl_entries[rl].as_slice()[i];
                if let Ok(words) =
                    nv_rs_core::fifo::single_channel_runlist(nv_rs_core::fifo::RunlistChannel {
                        tsg,
                        channel: ch,
                        runqueue: 0,
                        instance_address: inst,
                        instance_aperture: Aperture::Video,
                        userd_address: userd,
                        userd_aperture: Aperture::SystemCoherent,
                        timeslice_scale: 3,
                        timeslice_timeout: 0x80,
                    })
                {
                    let _ = self.runlist_group(gpu, [words[0], words[1], words[2], words[3]]);
                    let _ = self.runlist_channel(gpu, [words[4], words[5], words[6], words[7]]);
                }
            }
        }
        status::OK
    }

    fn runlist_group(&mut self, _gpu: u32, header: [u32; 4]) -> NvStatus {
        let tsg_id = header[2] & 0xfff;
        let active_rl = self.runlist_active as u8;
        self.record_tsg(tsg_id, active_rl);
        let rl = self.runlist_active as usize;
        let buf = self.runlist_bufs[rl][usize::from(self.runlist_flip[rl])];
        let base = buf + u64::from(self.runlist_write_pos);
        if self.arch_mode.is_legacy_8b_runlist() {
            // Maxwell & Pascal (`_nv040406rm`): 8-byte TSG header entry.
            // `channel_image::runlist_header`: header[1] = length, header[0][19:16] = scale,
            // header[0][31:24] = timeout.
            let tsg_len = (header[1] & 0xff) as u8;
            let ts_scale = ((header[0] >> 16) & 0xf) as u8;
            let ts_timeout = ((header[0] >> 24) & 0xff) as u8;
            let v1 = legacy_fifo::encode_runlist_tsg_v1(tsg_id, tsg_len, ts_scale, ts_timeout);
            self.pramin_write32(base, v1[0]);
            self.pramin_write32(base + 4, v1[1]);
            self.runlist_write_pos += 8;
        } else {
            for (i, &w) in header.iter().enumerate() {
                self.pramin_write32(base + 4 * (i as u64), w);
            }
            self.runlist_write_pos += 16;
        }
        self.runlist_entries += 1;
        status::OK
    }

    fn runlist_channel(&mut self, _gpu: u32, entry: [u32; 4]) -> NvStatus {
        let rl = self.runlist_active as usize;
        let buf = self.runlist_bufs[rl][usize::from(self.runlist_flip[rl])];
        let base = buf + u64::from(self.runlist_write_pos);
        if self.arch_mode.is_legacy_8b_runlist() {
            // Maxwell & Pascal (`_nv040406rm`): 8-byte CHID runlist entry.
            // `fifo::single_channel_runlist`: CHID lives in entry[2][11:0].
            let chid = entry[2] & 0x0fff;
            let v1 = legacy_fifo::encode_runlist_channel_v1(chid);
            self.pramin_write32(base, v1[0]);
            self.pramin_write32(base + 4, v1[1]);
            self.runlist_write_pos += 8;
        } else {
            for (i, &w) in entry.iter().enumerate() {
                self.pramin_write32(base + 4 * (i as u64), w);
            }
            self.runlist_write_pos += 16;
        }
        self.runlist_entries += 1;
        status::OK
    }

    // hwtest 11: the builder that actually runs runlist 0 on GM107 is `ChannelTable::submit_runlist`
    // (`src/nvidia/src/rmapi/channel.rs:2144-2207`), not `uvm_submit_ce_runlist` — which is why
    // the hwtest 10 chid notes never printed (`uvm_rl_entries[0]` is empty there). These two
    // hooks let the real builder report what it wrote.
    fn channel_scheduled(
        &mut self,
        _gpu: u32,
        runlist: u32,
        tsg: u32,
        chid: u32,
        instance: Instance,
    ) {
        if chid < 8 {
            self.chid_inst[chid as usize] = instance.address;
        }
        // hwtest 26: the C-side GSP bind writes RAMFC +0x84 = 0x60400000 (extra bit 30;
        // our fifo::initialize_ramfc writes 0x20400000 but channel_image::ramfc_words
        // writes the word back as-read, preserving the GSP's value). Stock GM107 and
        // nouveau gk104 chan_ramfc_write both use 0x20400000: clear bit 30 for Maxwell
        // at schedule time (after the GSP's bind-time write), readback note follows.
        if self.arch_mode.is_maxwell() && instance.address != 0 {
            let ramfc_84 = self.pramin_read32(instance.address + 0x84);
            if (ramfc_84 & 0x4000_0000) != 0 {
                self.pramin_write32(instance.address + 0x84, ramfc_84 & 0xbfff_ffff);
            }
            self.note_bringup(NOTE_RAMFC_84_FIX, self.pramin_read32(instance.address + 0x84));
        }
        let slot = chid & 0x1f;
        self.note_bringup(NOTE_RL_CH_GROUP_BASE + slot, tsg);
        self.note_bringup(
            NOTE_RL_CH_CTX_LO_BASE + slot,
            self.pramin_read32(instance.address + 0x210),
        );
        self.note_bringup(
            NOTE_RL_CH_CTX_HI_BASE + slot,
            self.pramin_read32(instance.address + 0x214),
        );
        // Nouveau writes the runlist id into CCSR bits 16-19 at channel init
        // (`gpfifogk104.c:191`); ours were always 0. Done here rather than at bind time
        // because the bind path does not know the runlist, and it still lands before the
        // submit that lets PFIFO parse the list.
        let reg = CCSR_BASE + 4 + 8 * u64::from(chid);
        let cur = self.rd32(reg);
        self.wr32(reg, (cur & !0x000f_0000) | ((runlist & 0xf) << 16));
    }

    fn runlist_submit(&mut self, _gpu: u32, runlist: u32) -> NvStatus {
        let rl = runlist as usize;
        if rl >= MAX_RUNLISTS {
            return status::INVALID_ARGUMENT;
        }
        self.used_runlists |= 1u32 << rl;
        if runlist == 0 && !self.rl0_pre_submit_noted {
            // hwtest 9: capture the GR engine status before we schedule anything on runlist 0,
            // so a stale warm-stock "TSG 2" can be told apart from one we produced.
            self.rl0_pre_submit_noted = true;
            self.note_bringup(NOTE_RL0_PRE_ENG_STATUS, self.rd32(0x2640));
        }
        let idx = usize::from(self.runlist_flip[rl]);
        let buf = self.runlist_bufs[rl][idx];
        self.flush_bus();
        self.wr32(RUNLIST_BASE_REG, (buf >> 12) as u32);
        self.wr32(RUNLIST_SUBMIT_REG, (runlist << 20) | self.runlist_entries);
        // `_nv028101rm` (slot +0x1e0): wait for NV_PFIFO_ENG_RUNLIST(rl) PENDING (bit 20) to
        // clear before returning, so subsequent CCSR unbind (`0x800000 + 8*ch = 0`) never races
        // with PFIFO runlist parsing and raises NV_PFIFO_INTR_0_BIND_ERROR (0x2100 bit 0).
        let eng_rl_reg = 0x2284u64 + 8 * u64::from(runlist);
        let mut cleared = false;
        for _ in 0..50_000 {
            if self.rd32(eng_rl_reg) & (1 << 20) == 0 {
                cleared = true;
                break;
            }
            unsafe { nv_rs_os_busy_us(1) };
        }
        self.runlist_flip[rl] ^= 1;
        if runlist == 0 {
            // hwtest 8: CCSR(2) right after the runlist 0 submit, plus the runlist 0 dump
            // (base from `0x2280` in 4K units, count from `0x2284`) so the next run can check
            // whether the entries are the Maxwell 8-byte format (`_nv040406rm`, what
            // `runlist_channel` writes on this arch) or GV100's 16-byte ones.
            self.note_bringup(NOTE_CCSR_POST_SUBMIT, self.rd32(CCSR_CH2_STATUS));
            self.note_bringup(NOTE_RL0_OUR_BASE, (buf >> 12) as u32);
            self.note_bringup(NOTE_RL0_OUR_COUNT, self.runlist_entries);
            // hwtest 10: the chid -> TSG (RM channel group) map and each channel's GR context
            // pointer — a TSG's channels must share one GR ctx. Emitted here rather than in
            // runlist_begin so it prints whichever branch built the list.
            let m = usize::min(self.uvm_rl_entries[rl].len(), 32);
            for k in 0..m {
                let (tsg, ch, inst, _) = self.uvm_rl_entries[rl].as_slice()[k];
                let slot = u32::from(ch) & 0x1f;
                self.note_bringup(NOTE_RL_CH_GROUP_BASE + slot, u32::from(tsg));
                self.note_bringup(
                    NOTE_RL_CH_CTX_LO_BASE + slot,
                    self.pramin_read32(inst + 0x210),
                );
                self.note_bringup(
                    NOTE_RL_CH_CTX_HI_BASE + slot,
                    self.pramin_read32(inst + 0x214),
                );
            }
            let rl_base = self.rd32(0x2280);
            let info = self.rd32(0x2284);
            self.note_bringup(NOTE_RL0_BASE, rl_base);
            self.note_bringup(NOTE_RL0_INFO, info);
            if rl_base != 0 {
                let count = (info & 0xffff).min(16u32);
                let addr = u64::from(rl_base) << 12;
                for i in 0..count {
                    let entry = addr + u64::from(i) * 8;
                    self.note_bringup(
                        NOTE_RL0_ENTRY_BASE + i * 2,
                        self.pramin_read32(entry),
                    );
                    self.note_bringup(
                        NOTE_RL0_ENTRY_BASE + i * 2 + 1,
                        self.pramin_read32(entry + 4),
                    );
                }
            }
        }
        // hwtest 11: runlist 4 DOES schedule (PBDMA1 holds chid 8), so dump it the same way
        // as runlist 0 and compare the two shapes byte for byte.
        if runlist == 4 {
            let rl_base = self.rd32(0x22a0);
            let info = self.rd32(0x22a4);
            self.note_bringup(NOTE_RL4_BASE, rl_base);
            self.note_bringup(NOTE_RL4_INFO, info);
            if rl_base != 0 {
                let count = (info & 0xffff).min(16u32);
                let addr = u64::from(rl_base) << 12;
                for i in 0..count {
                    let entry = addr + u64::from(i) * 8;
                    self.note_bringup(
                        NOTE_RL4_ENTRY_BASE + i * 2,
                        self.pramin_read32(entry),
                    );
                    self.note_bringup(
                        NOTE_RL4_ENTRY_BASE + i * 2 + 1,
                        self.pramin_read32(entry + 4),
                    );
                }
            }
        }
        if cleared {
            status::OK
        } else {
            NvStatus(0x65) // NV_ERR_TIMEOUT
        }
    }

    fn timeslice_fields(&mut self, _gpu: u32, _microseconds: u64) -> Result<(u8, u8), NvStatus> {
        Ok((0x80, 3))
    }

    fn set_timeslice(
        &mut self,
        _gpu: u32,
        _runlist: Option<u32>,
        _group: u32,
        _microseconds: u64,
    ) -> NvStatus {
        status::OK
    }

    fn preempt_group(
        &mut self,
        _gpu: u32,
        group: u32,
        wait: bool,
        _timeout_us: Option<u32>,
    ) -> NvStatus {
        // Video-engine runlists (NVDEC/NVENC/SEC2, runlists 1..=5) do not support hardware
        // TSG_PREEMPT (0x2634) without running decode/encode falcon firmware; writing
        // 0x2634 would leave bit 20 PENDING stuck and stall host PFIFO. Caller's empty
        // runlist submit and CCSR unbind cleanly retire the channel.
        // Note: GR0 (runlist 0) and LCEs CE2..CE8 (runlists 6..=12) MUST use real hardware
        // TSG_PREEMPT (0x2634).
        // 29bg: on GM107 only runlists 1..=3 are video (NVDEC/NVENC/SEC); runlist 4 is CE0
        // (see engine_runlist). Skipping it left process 1's CE TSG resident on CE0, so a
        // second CUDA process's CE channels stayed PENDING and cuCtxCreate hung.
        let video_max: u8 = if self.arch_mode.is_maxwell() { 3 } else { 5 };
        if let Some(rl_u8) = self.tsg_runlist_of(group) {
            if (1..=video_max).contains(&rl_u8) {
                let rl = rl_u8 as u32;
                let rl_bit = 1u32 << (rl & 31);
                let sched = self.rd32(SCHED_DISABLE_REG);
                self.wr32(SCHED_DISABLE_REG, sched | rl_bit);
                self.clear_pfifo_pbdma_intrs();
                self.wr32(SCHED_DISABLE_REG, sched & !rl_bit);
                self.flush_bus();
                return status::OK;
            }
        }
        self.wr32(TSG_PREEMPT_REG, 0x0100_0000 | (group & 0xfff));
        if wait {
            let mut cleared = false;
            for _ in 0..50_000 {
                if self.rd32(TSG_PREEMPT_REG) & (1 << 20) == 0 {
                    cleared = true;
                    break;
                }
                unsafe { nv_rs_os_busy_us(1) };
            }
            self.flush_bus();
            if !cleared {
                return NvStatus(0x65); // NV_ERR_TIMEOUT
            }
        }
        status::OK
    }

    fn video_notify_begin(&mut self, _gpu: u32, _address: u64, _size: u64) -> NvStatus {
        status::OK
    }

    fn video_notify_write(
        &mut self,
        _gpu: u32,
        address: u64,
        offset: u64,
        bytes: &[u8],
    ) -> NvStatus {
        let mut i = 0usize;
        while i + 4 <= bytes.len() {
            let w = u32::from_le_bytes([bytes[i], bytes[i + 1], bytes[i + 2], bytes[i + 3]]);
            self.pramin_write32(address + offset + (i as u64), w);
            i += 4;
        }
        self.flush_bus();
        status::OK
    }

    fn video_notify_end(&mut self, _gpu: u32, _address: u64) {}

    fn video_object_alloc(
        &mut self,
        _gpu: u32,
        channel: u32,
        runlist: u32,
        instance: Instance,
        _class: u32,
    ) -> NvStatus {
        if !self.active || self.pci.is_null() {
            return status::OK;
        }
        // `_nv028382rm` -> `_nv019334rm` -> `_nv028292rm`:
        // 1. Allocate 4 KiB zeroed Falcon engine context buffer in VRAM and map into the
        //    channel's VA space (`PDE3` at instance + 0x200).
        let Some(ctx_phys) = self.alloc_vram(0x1000, 0x1000) else {
            return status::NO_MEMORY;
        };
        self.pramin_zero(ctx_phys, 0x1000);
        let pdb_lo = self.pramin_read32(instance.address + 0x200);
        let pdb_hi = self.pramin_read32(instance.address + 0x204);
        let pde3 = u64::from(pdb_lo & !0xfff) | (u64::from(pdb_hi & 0xff) << 32);
        let (wfi_lo, wfi_hi) = if pde3 != 0 && (pdb_lo & 0x3) == 0 {
            let va = 0x7f_fff0_0000u64 + u64::from(channel & 0xfff) * 0x1000;
            if let Some(pte4k) = self.walk_or_alloc_v2_pte4k(pde3, va) {
                let pte_idx = (va >> 12) & 0x1ff;
                self.pramin_write64(pte4k + pte_idx * 8, ((ctx_phys >> 12) << 8) | 0x01);
                self.flush_bus();
                self.flush_tlb(pde3);
                (((va as u32) & !0xfff) | 0x4, ((va >> 32) as u32) & 0xff)
            } else {
                ((ctx_phys as u32) & !0xfff, ((ctx_phys >> 32) as u32) & 0xff)
            }
        } else {
            ((ctx_phys as u32) & !0xfff, ((ctx_phys >> 32) as u32) & 0xff)
        };
        // 2. `_nv028292rm`: disable & preempt the channel's runlist before updating
        //    `NV_RAMIN_ENGINE_WFI_PTR_LO/HI` (0x210/0x214) and `NV_RAMFC_TARGET` (0xac |= 0x1_0000)
        //    so PBDMA reloads the updated RAMFC with `ENG_CTX_VALID = 1`.
        let rl_bit = 1u32 << (runlist & 31);
        let sched = self.rd32(SCHED_DISABLE_REG);
        self.wr32(SCHED_DISABLE_REG, sched | rl_bit);
        self.wr32(RUNLIST_PREEMPT_REG, rl_bit);
        for _ in 0..50_000 {
            if (self.rd32(RUNLIST_PREEMPT_REG) & rl_bit) == 0 {
                break;
            }
            unsafe { nv_rs_os_busy_us(1) };
        }
        self.pramin_write32(instance.address + 0x210, wfi_lo);
        self.pramin_write32(instance.address + 0x214, wfi_hi);
        let ramfc_ac = self.pramin_read32(instance.address + 0xac);
        self.pramin_write32(instance.address + 0xac, ramfc_ac | 0x1_0000);
        self.flush_bus();
        self.wr32(SCHED_DISABLE_REG, sched & !rl_bit);
        self.flush_bus();
        status::OK
    }

    fn gr_object_alloc(&mut self, _gpu: u32, _object: &GrObject) -> NvStatus {
        status::OK
    }

    fn gr_object_free(&mut self, _gpu: u32, _object: &GrObject) {}

    fn gr_context_buffers(
        &mut self,
        _gpu: u32,
        _group: u32,
        buffers: &mut [ContextBuffer; CONTEXT_BUFFERS],
    ) -> Result<usize, NvStatus> {
        let count = self.gr_ctx_count.min(CONTEXT_BUFFERS);
        for (dst, src) in buffers.iter_mut().zip(self.gr_ctx_sizes.iter()).take(count) {
            *dst = *src;
        }
        Ok(count)
    }

    fn promote_ctx(
        &mut self,
        _gpu: u32,
        _group: u32,
        _channel: u32,
        instance: Instance,
        entries: &[PromoteEntry],
    ) -> NvStatus {
        for entry in entries {
            if entry.buffer_id == 0 && entry.gpu_virt_addr != 0 {
                // Commit NV_RAMIN_ENGINE_WFI_PTR_LO/HI (0x210/0x214): `_nv027693rm`
                // writes `(va & !0xfff) | 4` (VIRTUAL=4, VID_MEM=0) and `(va >> 32) & 0xff`,
                // and `_nv028292rm` sets RAMFC +0xac bit 16 (matching `_nv019334rm`).
                let va = entry.gpu_virt_addr;
                let lo = ((va as u32) & !0xfff) | 0x4;
                let hi = ((va >> 32) as u32) & 0xff;
                self.pramin_write32(instance.address + 0x210, lo);
                self.pramin_write32(instance.address + 0x214, hi);
                let ramfc_ac = self.pramin_read32(instance.address + 0xac);
                self.pramin_write32(instance.address + 0xac, ramfc_ac | 0x1_0000);
                self.flush_bus();
            }
        }
        status::OK
    }

    fn evict_ctx(&mut self, gpu: u32, group: u32, channel: u32, instance: Instance) -> NvStatus {
        // Disable channel and preempt its TSG BEFORE clearing NV_RAMIN_ENGINE_WFI_PTR
        // (instance + 0x210/0x214), so FECS cleanly saves/unloads any resident GR context
        // instead of faulting with NV_PGRAPH_INTR_FECS_ERROR (0x80000) on later preemption.
        let _ = self.disable(gpu, channel);
        let _ = self.preempt_group(gpu, group, true, None);
        self.flush_bus();
        self.pramin_write32(instance.address + 0x210, 0x4);
        self.pramin_write32(instance.address + 0x214, 0);
        self.flush_bus();
        status::OK
    }

    fn scrub_video_memory(
        &mut self,
        _gpu: u32,
        offset: u64,
        bytes: u64,
        runlists: &dyn RunlistOwner,
    ) -> NvStatus {
        if !self.active || bytes == 0 || !matches!(self.arch_mode, EngineArchMode::VoltaGv100) {
            return status::OK;
        }
        match self.scrub_ce_memset_zero(offset, bytes, runlists) {
            ScrubCeOutcome::Done => status::OK,
            ScrubCeOutcome::RetirePending => NvStatus(0x65), // NV_ERR_TIMEOUT: CE work may still be in flight
            ScrubCeOutcome::Unavailable => {
                if bytes <= 0x1_0000 {
                    self.pramin_zero(offset, bytes);
                    self.flush_bus();
                    status::OK
                } else {
                    NvStatus(0x65) // NV_ERR_TIMEOUT
                }
            }
        }
    }
}

/// Maximum number of concurrently active live GPUs supported by `LiveEnginePool`.
pub const MAX_LIVE_GPUS: usize = 8;

/// Multi-GPU dispatcher routing `rmapi::channel::Engine` calls by `gpu_id` to per-GPU
/// `LiveEngine` instances.
pub struct LiveEnginePool {
    engines: [LiveEngine; MAX_LIVE_GPUS],
}

impl LiveEnginePool {
    pub const fn new() -> Self {
        Self {
            engines: [const { LiveEngine::new() }; MAX_LIVE_GPUS],
        }
    }

    pub fn by_gpu(&self, gpu_id: u32) -> Option<&LiveEngine> {
        self.engines.iter().find(|e| e.active && e.gpu_id == gpu_id)
    }

    pub fn by_gpu_mut(&mut self, gpu_id: u32) -> Option<&mut LiveEngine> {
        self.engines
            .iter_mut()
            .find(|e| e.active && e.gpu_id == gpu_id)
    }

    pub fn any_fault_buffer_enabled(&self) -> bool {
        self.engines
            .iter()
            .any(|e| e.active && e.fault_ring.enabled)
    }

    pub fn service_all_replayable_faults(
        &mut self,
        mapper: &mut impl FaultPageMapper,
    ) -> Option<(ServiceSummary, u32)> {
        let mut total = ServiceSummary {
            raw_fetched: 0,
            coalesced_count: 0,
            pages_mapped: 0,
            already_mapped: 0,
            cancelled: 0,
            replay_issued: ReplayType::None,
            first_cancelled: None,
        };
        let mut cancelled_gpu_id = 0u32;
        let mut any = false;
        for eng in self.engines.iter_mut() {
            if eng.active && eng.fault_ring.enabled {
                if let Some(s) = eng.service_replayable_faults(mapper) {
                    any = true;
                    total.raw_fetched = total.raw_fetched.saturating_add(s.raw_fetched);
                    total.coalesced_count = total.coalesced_count.saturating_add(s.coalesced_count);
                    total.pages_mapped = total.pages_mapped.saturating_add(s.pages_mapped);
                    total.already_mapped = total.already_mapped.saturating_add(s.already_mapped);
                    total.cancelled = total.cancelled.saturating_add(s.cancelled);
                    if s.replay_issued != ReplayType::None {
                        total.replay_issued = s.replay_issued;
                    }
                    if total.first_cancelled.is_none() && s.first_cancelled.is_some() {
                        total.first_cancelled = s.first_cancelled;
                        cancelled_gpu_id = eng.gpu_id;
                    }
                }
            }
        }
        any.then_some((total, cancelled_gpu_id))
    }

    #[allow(clippy::too_many_arguments)]
    #[inline(never)]
    pub fn activate(
        &mut self,
        gpu_id: u32,
        pci: *mut c_void,
        main_ctx_size: u64,
        bar1_base: u64,
        vram_usable: u64,
        golden: &nv_rs_core::gpu::gr_golden::GoldenRegions<'_>,
        runlists: &dyn RunlistOwner,
    ) {
        let slot = self
            .engines
            .iter()
            .position(|e| e.active && e.gpu_id == gpu_id)
            .or_else(|| self.engines.iter().position(|e| !e.active));
        if let Some(idx) = slot {
            self.engines[idx].activate(
                gpu_id,
                pci,
                main_ctx_size,
                bar1_base,
                vram_usable,
                golden,
                runlists,
            );
        }
    }

    #[inline(never)]
    pub fn activate_legacy(
        &mut self,
        gpu_id: u32,
        pci: *mut c_void,
        profile: &'static LegacyChipProfile,
        main_ctx_size: u64,
        vram_bytes: u64,
    ) {
        let slot = self
            .engines
            .iter()
            .position(|e| e.active && e.gpu_id == gpu_id)
            .or_else(|| self.engines.iter().position(|e| !e.active));
        if let Some(idx) = slot {
            self.engines[idx].activate_legacy(gpu_id, pci, profile, main_ctx_size, vram_bytes);
        }
    }

    /// Runs one dynamic PMU thermal/fan/power/P-state control tick across all active GPUs.
    #[allow(dead_code)]
    #[inline(never)]
    pub fn pmu_control_tick_all(&mut self) {
        for eng in self.engines.iter_mut() {
            if eng.active && !eng.pci.is_null() {
                let _ = eng.pmu_control_tick();
            }
        }
    }

    /// Handles live PMU & MIG subdevice controls (`0x20802609`, `0x20802620`, `0x20802608`,
    /// `0x20802607`, `0x20803801`) on an active `LiveEngine`.
    /// Returns `Some(NvStatus)` if handled by the live engine, or `None` to fall through.
    #[inline(never)]
    pub fn handle_pmu_mig_control(
        &mut self,
        gpu_id: u32,
        cmd: u32,
        params: &mut [u8],
    ) -> Option<NvStatus> {
        let eng = if gpu_id != 0 {
            self.by_gpu_mut(gpu_id)?
        } else {
            self.engines.iter_mut().find(|e| e.active)?
        };
        let _ = legacy_hal::chip::profile_for_chip; // keep legacy_hal import cleanly used
        match cmd {
            // NV2080_CTRL_CMD_PMGR_PWR_POLICY_GET_STATUS (`_nv058605rm`, 0x38 bytes)
            0x2080_2609 if params.len() >= 0x38 => {
                let _ = eng.pmu_control_tick();
                let mut buf = [0u8; 0x38];
                let st = eng.pmu_get_power_status(&mut buf);
                if st == NvStatus::OK {
                    for (i, &b) in buf.iter().enumerate() {
                        params[i] = core::hint::black_box(b);
                    }
                }
                Some(st)
            }
            // NV2080_CTRL_CMD_PMGR_PWR_POLICY_SET_CONTROL (`_nv058606rm`, 0x38 bytes)
            0x2080_2620 if params.len() >= 0x38 => {
                let mut buf = [0u8; 0x38];
                for (i, slot) in buf.iter_mut().enumerate() {
                    *slot = core::hint::black_box(params[i]);
                }
                Some(eng.pmu_apply_power_control(&buf))
            }
            // NV2080_CTRL_CMD_THERMAL_COOLER_GET_MODE (`_nv058570rm`)
            0x2080_2608 if !params.is_empty() => {
                let _ = eng.pmu_control_tick();
                params[0] = eng.pmu_get_fan_mode();
                Some(NvStatus::OK)
            }
            // NV2080_CTRL_CMD_CLK_VALIDATE_DOMAIN (`_nv058684rm`)
            0x2080_2607 if params.len() >= 4 => {
                let dom = u32::from_le_bytes([params[0], params[1], params[2], params[3]]);
                Some(eng.pmu_validate_clock_domain(dom))
            }
            // NV2080_CTRL_CMD_GPU_GET_MIG_MODE / KMIGMGR active query (`_nv041838rm`, 4 bytes)
            // Must NOT hijack 1928-byte `NV2080_CTRL_CMD_GRMGR_GET_GR_FS_INFO` (`_nv057954rm`).
            0x2080_3801 if params.len() == 4 => {
                let flags = u32::from(eng.mig_mgr.is_mig_active())
                    | (u32::from(eng.mig_mgr.hw_supported) << 1);
                let b = flags.to_le_bytes();
                params[0] = b[0];
                params[1] = b[1];
                params[2] = b[2];
                params[3] = b[3];
                Some(NvStatus::OK)
            }
            _ => None,
        }
    }

    #[inline(never)]
    pub fn deactivate_gpu(&mut self, gpu_id: u32) {
        for eng in self.engines.iter_mut() {
            if eng.active && eng.gpu_id != gpu_id {
                for link in eng.nvlink_links.iter_mut() {
                    if link.remote_gpu_id == gpu_id {
                        link.active = false;
                        link.remote_gpu_id = 0;
                        link.remote_link = 0;
                    }
                }
            }
        }
        for eng in self.engines.iter_mut() {
            if eng.gpu_id == gpu_id && (eng.active || !eng.pci.is_null()) {
                eng.deactivate();
            }
        }
    }

    /// Marks `gpu_id` as MINION-ready and automatically discovers & trains all GV100
    /// NVLink 2.0 peer links across all currently active `nvlink_ready` GPUs.
    #[inline(never)]
    pub fn set_nvlink_ready_and_train(&mut self, gpu_id: u32, runlists: &dyn RunlistOwner) {
        use nv_rs_core::gpu::nvlink_gv100 as nvl;
        if let Some(eng) = self.by_gpu_mut(gpu_id) {
            eng.nvlink_ready = true;
        } else {
            return;
        }
        let ready_count = self
            .engines
            .iter()
            .filter(|e| e.active && e.nvlink_ready)
            .count();
        if ready_count < 2 {
            return;
        }

        // 1a. Exact GV100 `_nv038279rm` (`ioctrlSetupLinkPlls_GV100`) + `nvlink_initialize.c` order —
        //     run ONCE per GPU (`!eng.nvlink_phy_init_done`) so probing later GPUs never re-sends
        //     INITPLL/INITPHY to already-initialized PLL pairs or links waiting in HWCFG/ACTIVE:
        //     - Step 0: INITRXTERM (0x05) on links in INIT (enables RX termination for peer RX_DET).
        //     - Step 1 (`_nv047367rm`): INITPLL (0x20, 25.78125 Gbps) ONLY on PLL master links (0, 2, 4)
        //       when neither master nor slave is already in SWCFG/ACTIVE.
        //     - Step 2 (`_nv037939rm`): IOCTRL+0x800 |= 0x40.
        //     - Step 3 (`_nv038543rm` -> `_nv021147rm`): GV100 TX clock switch to PLL via
        //       `0x132410 |= 0x1000`, `0x22424 = (rd & 0xffffc3f8) | 0x1c17`,
        //       `0x132420 + link*0x10 &= !1`, poll `(0x132424 + link*0x10) & 0x20 == 0`.
        //     - Step 4: INITPHY (1) on links still in INIT (0).
        for eng in self.engines.iter_mut() {
            if !(eng.active && eng.nvlink_ready && !eng.nvlink_phy_init_done) {
                continue;
            }
            for link in 0..6u8 {
                if nvl::link_state(eng, link) == nvl::LINK_STATE_INIT {
                    let _ = nvl::send_dlcmd(eng, link, nvl::DLCMD_INITRXTERM, |us| unsafe {
                        nv_rs_os_busy_us(us);
                    });
                }
            }
            for &master in &nvl::GV100_PLL_MASTER_LINKS {
                let slave = master + 1;
                let st_m = nvl::link_state(eng, master);
                let st_s = nvl::link_state(eng, slave);
                let pll_in_use = st_m == nvl::LINK_STATE_SWCFG
                    || st_m == nvl::LINK_STATE_ACTIVE
                    || st_s == nvl::LINK_STATE_SWCFG
                    || st_s == nvl::LINK_STATE_ACTIVE;
                if !pll_in_use {
                    let _ = nvl::send_dlcmd(eng, master, nvl::DLCMD_INITPLL, |us| unsafe {
                        nv_rs_os_busy_us(us);
                    });
                }
            }
            // `_nv037939rm`: IOCTRL+0x800 |= 0x40 between INITPLL and clk switch.
            nvl::enable_ioctrl_pll_clk(eng);
            // `_nv038543rm` -> `_nv021147rm`: GV100 NVLink TX clock switch to PLL.
            nvl::enable_nvlink_refclk(eng, |us| unsafe {
                nv_rs_os_busy_us(us);
            });
        }
        for eng in self.engines.iter_mut() {
            if !(eng.active && eng.nvlink_ready && !eng.nvlink_phy_init_done) {
                continue;
            }
            for link in 0..6u8 {
                if nvl::link_state(eng, link) == nvl::LINK_STATE_INIT {
                    let _ = nvl::send_dlcmd(eng, link, nvl::DLCMD_INITPHY, |us| unsafe {
                        nv_rs_os_busy_us(us);
                    });
                }
            }
        }
        // 1b. RXCAL (`_nv038447rm`): enable RXCAL on newly-initialized links not yet in SWCFG/ACTIVE,
        //     wait 200 us, poll done.
        for eng in self.engines.iter_mut() {
            if !(eng.active && eng.nvlink_ready && !eng.nvlink_phy_init_done) {
                continue;
            }
            for link in 0..6u8 {
                let st = nvl::link_state(eng, link);
                if st != nvl::LINK_STATE_SWCFG && st != nvl::LINK_STATE_ACTIVE {
                    nvl::start_rxcal(eng, link);
                }
            }
        }
        unsafe { nv_rs_os_busy_us(200) };
        for eng in self.engines.iter_mut() {
            if !(eng.active && eng.nvlink_ready && !eng.nvlink_phy_init_done) {
                continue;
            }
            for link in 0..6u8 {
                let st = nvl::link_state(eng, link);
                if st != nvl::LINK_STATE_SWCFG && st != nvl::LINK_STATE_ACTIVE {
                    let _ = nvl::wait_rxcal_done(eng, link, 20, |us| unsafe {
                        nv_rs_os_busy_us(us);
                    });
                }
            }
        }
        // 1c. TX_DATA_READY (`_nv037898rm`): INITLANEENABLE (3) -> INITDLPL (4) on newly-initialized
        //     links not yet in SWCFG/ACTIVE (covers both fresh-boot INIT and reload-stale HWCFG).
        for &cmd in &[nvl::DLCMD_INITLANEENABLE, nvl::DLCMD_INITDLPL] {
            for eng in self.engines.iter_mut() {
                if !(eng.active && eng.nvlink_ready && !eng.nvlink_phy_init_done) {
                    continue;
                }
                for link in 0..6u8 {
                    let st = nvl::link_state(eng, link);
                    if st != nvl::LINK_STATE_SWCFG && st != nvl::LINK_STATE_ACTIVE {
                        let _ = nvl::send_dlcmd(eng, link, cmd, |us| unsafe {
                            nv_rs_os_busy_us(us);
                        });
                    }
                }
            }
        }
        // 1d. Init NVLTLC (`_nv038166rm`) + per-link NVLMIF (`_nv038151rm`) on newly-initialized
        //     GPUs, then request SWCFG/SAFE (0xf0014 / 0xf0024). Also nudge any non-active link
        //     on previously-initialized GPUs that dropped back to INIT (0) without touching PLL/PHY.
        //     Per `nvlink_initialize.c`, do NOT write TX_SAFE (0x64) before SWCFG.
        for eng in self.engines.iter_mut() {
            if !(eng.active && eng.nvlink_ready) {
                continue;
            }
            if !eng.nvlink_phy_init_done {
                for link in 0..6u8 {
                    let st = nvl::link_state(eng, link);
                    nvl::init_tlc(eng, link);
                    nvl::init_mif(eng, link);
                    if st == nvl::LINK_STATE_ACTIVE {
                        nvl::request_active_to_safe(eng, link);
                    } else if st != nvl::LINK_STATE_SWCFG {
                        nvl::request_safe_state(eng, link);
                    }
                }
                eng.nvlink_phy_init_done = true;
            } else {
                for link in 0..6u8 {
                    if !eng.nvlink_links[link as usize].active
                        && nvl::link_state(eng, link) == nvl::LINK_STATE_INIT
                    {
                        nvl::request_safe_state(eng, link);
                    }
                }
            }
        }
        // Wait 100 ms for newly paired physical links to complete HWCFG -> SAFE (SWCFG == 2).
        for _ in 0..100u32 {
            unsafe { nv_rs_os_busy_us(1000) };
        }

        // 2. Write unique AN0 discovery tokens on every SAFE non-ACTIVE link.
        for eng in self.engines.iter_mut() {
            if !(eng.active && eng.nvlink_ready) {
                continue;
            }
            let gid = eng.gpu_id;
            for link in 0..6u8 {
                if !eng.nvlink_links[link as usize].active
                    && nvl::link_state(eng, link) == nvl::LINK_STATE_SWCFG
                {
                    let tok = nvl::make_discovery_token(gid, link);
                    let _ = nvl::write_discovery_token(eng, link, tok, |us| unsafe {
                        nv_rs_os_busy_us(us);
                    });
                }
            }
        }
        for _ in 0..20u32 {
            unsafe { nv_rs_os_busy_us(1000) };
        }

        // 3. Read AN0 discovery tokens and record newly discovered remote peers.
        let mut newly_discovered = false;
        for eng in self.engines.iter_mut() {
            if !(eng.active && eng.nvlink_ready) {
                continue;
            }
            let gid = eng.gpu_id;
            for link in 0..6u8 {
                if !eng.nvlink_links[link as usize].active
                    && nvl::link_state(eng, link) == nvl::LINK_STATE_SWCFG
                {
                    if let Some(tok) =
                        nvl::read_discovery_token(eng, link, |us| unsafe { nv_rs_os_busy_us(us) })
                    {
                        if let Some((rem_gpu, rem_link)) = nvl::parse_discovery_token(tok) {
                            if rem_gpu != gid {
                                eng.nvlink_links[link as usize].remote_gpu_id = rem_gpu;
                                eng.nvlink_links[link as usize].remote_link = rem_link;
                                newly_discovered = true;
                            }
                        }
                    }
                }
            }
        }
        if !newly_discovered {
            return;
        }

        // 3b. Run GV100 MINION link negotiation & equalization (`_nv038499rm` modes
        //     0x13/0x14/0x16 -> DLCMD 0x0d INITNEGOTIATE, 0x0e INITOPTIMIZE, 0x0f POST_INITOPTIMIZE)
        //     simultaneously across both ends of all newly discovered links before SAFE -> HS.
        for &dlcmd in &[
            nvl::DLCMD_INITNEGOTIATE,
            nvl::DLCMD_INITOPTIMIZE,
            nvl::DLCMD_POST_INITOPTIMIZE,
        ] {
            for eng in self.engines.iter_mut() {
                if !(eng.active && eng.nvlink_ready) {
                    continue;
                }
                for link in 0..6u8 {
                    let info = eng.nvlink_links[link as usize];
                    if !info.active && info.remote_gpu_id != 0 {
                        nvl::start_dlcmd(eng, link, dlcmd);
                    }
                }
            }
            for _ in 0..500u32 {
                let mut all_ready = true;
                for eng in self.engines.iter_mut() {
                    if !(eng.active && eng.nvlink_ready) {
                        continue;
                    }
                    for link in 0..6u8 {
                        let info = eng.nvlink_links[link as usize];
                        if !info.active && info.remote_gpu_id != 0 {
                            if !nvl::dlcmd_is_ready(eng, link) {
                                all_ready = false;
                            }
                        }
                    }
                }
                if all_ready {
                    break;
                }
                unsafe { nv_rs_os_busy_us(1000) };
            }
        }

        // 4a. Issue NON-BLOCKING sublink SAFE -> HS (0x04) simultaneously on all discovered links.
        for eng in self.engines.iter_mut() {
            if !(eng.active && eng.nvlink_ready) {
                continue;
            }
            for link in 0..6u8 {
                let info = eng.nvlink_links[link as usize];
                if !info.active && info.remote_gpu_id != 0 {
                    nvl::start_sublink_hs(eng, link);
                }
            }
        }
        // Poll SUBLINK_CHANGE status (bits 1:0 == 0 -> DONE, 1 -> BUSY, 2 -> FAULT, `_nv038539rm`)
        // up to 500 ms before SAFE -> ACTIVE.
        for _ in 0..500u32 {
            let mut all_hs = true;
            for eng in self.engines.iter_mut() {
                if !(eng.active && eng.nvlink_ready) {
                    continue;
                }
                for link in 0..6u8 {
                    let info = eng.nvlink_links[link as usize];
                    if !info.active && info.remote_gpu_id != 0 {
                        if (nvl::sublink_change_status(eng, link) & 0x3) == 1 {
                            all_hs = false;
                        }
                    }
                }
            }
            if all_hs {
                break;
            }
            unsafe { nv_rs_os_busy_us(1000) };
        }
        // 4b. Issue NON-BLOCKING link SAFE -> ACTIVE (0xf0034) simultaneously on all discovered links.
        for eng in self.engines.iter_mut() {
            if !(eng.active && eng.nvlink_ready) {
                continue;
            }
            for link in 0..6u8 {
                let info = eng.nvlink_links[link as usize];
                if !info.active && info.remote_gpu_id != 0 {
                    nvl::request_active_state(eng, link);
                }
            }
        }

        // 5. Poll up to 500 ms until discovered links reach ACTIVE (state == 3).
        for _ in 0..500u32 {
            let mut all_up = true;
            for eng in self.engines.iter_mut() {
                if !(eng.active && eng.nvlink_ready) {
                    continue;
                }
                for link in 0..6u8 {
                    let info = eng.nvlink_links[link as usize];
                    if !info.active && info.remote_gpu_id != 0 {
                        if nvl::link_state(eng, link) != nvl::LINK_STATE_ACTIVE {
                            all_up = false;
                        }
                    }
                }
            }
            if all_up {
                break;
            }
            unsafe { nv_rs_os_busy_us(1000) };
        }

        // 6. Finalize active flags and log every newly trained link.
        for eng in self.engines.iter_mut() {
            if !(eng.active && eng.nvlink_ready) {
                continue;
            }
            let gid = eng.gpu_id;
            for link in 0..6u8 {
                let info = eng.nvlink_links[link as usize];
                if !info.active && info.remote_gpu_id != 0 {
                    let st = nvl::link_state(eng, link);
                    if st == nvl::LINK_STATE_ACTIVE {
                        eng.nvlink_links[link as usize].active = true;
                    } else {
                        eng.nvlink_links[link as usize].remote_gpu_id = 0;
                        eng.nvlink_links[link as usize].remote_link = 0;
                    }
                    unsafe {
                        nv_rs_nvlink_link_log(
                            gid,
                            u32::from(link),
                            info.remote_gpu_id,
                            u32::from(info.remote_link),
                            u32::from(st),
                            u32::from(nvl::LINK_STATE_ACTIVE),
                        );
                    }
                }
            }
            // Reprogram GV100 CE PCE2LCE topology for the actual discovered peer count.
            let mut peer_ids = [0u32; 6];
            let mut peer_counts = [0u32; 6];
            let mut num_peers = 0usize;
            for link in 0..6usize {
                let info = eng.nvlink_links[link];
                if info.active && info.remote_gpu_id != 0 {
                    let mut found = false;
                    for p in 0..num_peers {
                        if peer_ids[p] == info.remote_gpu_id {
                            peer_counts[p] += 1;
                            found = true;
                            break;
                        }
                    }
                    if !found && num_peers < 6 {
                        peer_ids[num_peers] = info.remote_gpu_id;
                        peer_counts[num_peers] = 1;
                        num_peers += 1;
                    }
                }
            }
            if num_peers > 0 {
                let mut max_links = 0u32;
                for p in 0..num_peers {
                    if peer_counts[p] > max_links {
                        max_links = peer_counts[p];
                    }
                }
                let fused_off = nvl::nvlink_is_fused_off(eng);
                let topo = nvl::select_gv100_pce2lce_topology(
                    fused_off,
                    0,
                    max_links,
                    num_peers as u32,
                );
                let mut topo_key = 0u64;
                for i in 0..9usize {
                    topo_key |= u64::from(topo.pce2lce[i] & 0xf) << (i * 4);
                }
                if eng.ce_pce2lce_key != topo_key {
                    // Quiesce & unbind the internal CE3 scrubber, then reset CE0..CE8 in
                    // NV_PMC_ENABLE (0x200) before changing PCE2LCE so newly-bonded PCEs
                    // (notably PCE8 -> LCE3) latch the updated PCE-to-LCE mapping cleanly
                    // instead of faulting with UNBOUND_INST_BLOCK.
                    let had_scrub = eng.scrub_ce.active;
                    let quiesced = !had_scrub || eng.stop_scrub_ce(runlists);
                    if quiesced {
                        const PMC_ENABLE_ALL_CE: u32 = (1 << 6)
                            | (1 << 7)
                            | (1 << 9)
                            | (1 << 10)
                            | (1 << 11)
                            | (1 << 21)
                            | (1 << 22)
                            | (1 << 23)
                            | (1 << 24);
                        let pmc = eng.rd32(0x200);
                        eng.wr32(0x200, pmc & !PMC_ENABLE_ALL_CE);
                        let _ = eng.rd32(0x200);
                        unsafe { nv_rs_os_busy_us(20) };
                        eng.wr32(0x200, pmc | PMC_ENABLE_ALL_CE);
                        let _ = eng.rd32(0x200);
                        unsafe { nv_rs_os_busy_us(20) };
                        let _ = nvl::configure_gv100_ce_pce2lce_for_topology(eng, topo);
                        eng.ce_pce2lce_key = topo_key;
                        if had_scrub {
                            eng.init_scrub_ce(runlists);
                        }
                    }
                }
            }
        }
    }

    /// Returns the 6-bit mask of ACTIVE NVLinks from `local_gpu` to `remote_gpu`.
    pub fn nvlink_mask_between(&self, local_gpu: u32, remote_gpu: u32) -> u8 {
        let Some(eng) = self.by_gpu(local_gpu) else {
            return 0;
        };
        let mut mask = 0u8;
        for (idx, link) in eng.nvlink_links.iter().enumerate() {
            if link.active && link.remote_gpu_id == remote_gpu {
                mask |= 1u8 << idx;
            }
        }
        mask
    }

    /// Iterates over all active engines with their `(gpu_id, active_mask, links)`.
    pub fn for_each_nvlink_state(
        &self,
        mut f: impl FnMut(u32, u32, [nv_rs_core::gpu::nvlink::NvlinkLiveLinkInfo; 6]),
    ) {
        for eng in self.engines.iter() {
            if !eng.active {
                continue;
            }
            let mut mask = 0u32;
            for (idx, link) in eng.nvlink_links.iter().enumerate() {
                if link.active {
                    mask |= 1u32 << idx;
                }
            }
            f(eng.gpu_id, mask, eng.nvlink_links);
        }
    }

    #[inline(never)]
    pub fn service_all_interrupts(&mut self) {
        for eng in self.engines.iter_mut() {
            if eng.active {
                eng.service_interrupts();
            }
        }
    }

    /// Programs one direction of the GV100 hardware PCIe P2P Mailbox (`_nv039581rm` ->
    /// `_nv018646rm` on `local`, `_nv018649rm` + `_nv039666rm` on `remote`).
    #[inline(never)]
    fn program_p2p_mailbox_one_way(
        local: &LiveEngine,
        bar0_l: u64,
        peer_l: u8,
        remote: &LiveEngine,
        bar0_r: u64,
        bar1_r: u64,
        peer_r: u8,
    ) {
        let local_to_remote = bar0_l.wrapping_add(0x13_9000);
        let remote_to_local = bar0_r.wrapping_add(0x13_9000);
        let remote_bar1_off = u64::from(peer_r) * 0x1_0000;
        let wmbox_addr = bar1_r.wrapping_add(remote_bar1_off);
        let off_l = u64::from(peer_l) * 0x40;
        let off_r = u64::from(peer_r) * 0x40;

        // 1. `0x20800a71` -> `_nv018646rm` (`busSetupMailboxLocal_GP100`/`GV100`) on `local`:
        let rreqmb = remote_to_local.wrapping_add(off_r).wrapping_add(0x68);
        let wreqmb = remote_to_local.wrapping_add(off_r).wrapping_add(0x70);
        local.wr32(0x13_9048 + off_l, rreqmb as u32);
        local.wr32(0x13_904c + off_l, (rreqmb >> 32) as u32);
        local.wr32(0x13_9050 + off_l, wmbox_addr as u32);
        local.wr32(0x13_9054 + off_l, (wmbox_addr >> 32) as u32);
        local.wr32(0x13_9058 + off_l, wreqmb as u32);
        local.wr32(0x13_905c + off_l, (wreqmb >> 32) as u32);
        let local_wmbox_lo = local.rd32(0x13_9040 + off_l);
        let local_wmbox_hi = local.rd32(0x13_9044 + off_l);
        let local_wmbox = (u64::from(local_wmbox_hi) << 32) | u64::from(local_wmbox_lo);

        // 2. `0x20800a72` -> `_nv018649rm` (`busSetupMailboxRemote_GP100`/`GV100`) on `remote`:
        let bar1_slot_cfg = (((remote_bar1_off >> 16) as u32) * 2) & 0x7_fffe;
        let rresp = local_to_remote
            .wrapping_add(0x1000)
            .wrapping_add(u64::from(peer_l) * 0x100);
        remote.wr32(0x13_9064 + off_r, bar1_slot_cfg);
        remote.wr32(0x13_92fc + off_r, rresp as u32);
        remote.wr32(0x13_9300 + off_r, (rresp >> 32) as u32);

        // 3. `_nv039666rm` (`kbusWriteP2PMailbox_GP100`/`GV100`) on `remote`:
        let _ = remote.rd32(0x13_9068 + off_r);
        remote.wr32(0x13_9068 + off_r, local_wmbox as u32);
        remote.wr32(0x13_906c + off_r, (local_wmbox >> 32) as u32);
    }

    /// Returns the assigned hardware peer ID (`0..7`) on `local_gpu` targeting `remote_gpu`,
    /// if a PCIe P2P Mailbox link is already active.
    pub fn peer_id_for(&self, local_gpu: u32, remote_gpu: u32) -> Option<u8> {
        let eng = self.by_gpu(local_gpu)?;
        eng.p2p_peers
            .iter()
            .position(|s| s.remote_gpu_id == remote_gpu && s.refcount > 0)
            .map(|idx| idx as u8)
    }

    /// Allocates peer IDs and programs the bidirectional GV100 hardware PCIe P2P Mailbox
    /// (`_nv039348rm` -> `_nv039581rm` in both directions) between `gpu_a` and `gpu_b`.
    #[inline(never)]
    pub fn setup_p2p_mailbox(
        &mut self,
        gpu_a: u32,
        bar0_a: u64,
        bar1_a: u64,
        gpu_b: u32,
        bar0_b: u64,
        bar1_b: u64,
    ) -> Option<(u8, u8)> {
        if gpu_a == 0 || gpu_b == 0 || gpu_a == gpu_b {
            return None;
        }
        let idx_a = self
            .engines
            .iter()
            .position(|e| e.active && e.gpu_id == gpu_a)?;
        let idx_b = self
            .engines
            .iter()
            .position(|e| e.active && e.gpu_id == gpu_b)?;
        if idx_a == idx_b {
            return None;
        }
        if let Some(peer_a) = self.engines[idx_a]
            .p2p_peers
            .iter()
            .position(|s| s.remote_gpu_id == gpu_b && s.refcount > 0)
        {
            let peer_b = self.engines[idx_a].p2p_peers[peer_a].remote_peer_id as usize;
            if peer_b < 8 && self.engines[idx_b].p2p_peers[peer_b].remote_gpu_id == gpu_a {
                self.engines[idx_a].p2p_peers[peer_a].refcount = self.engines[idx_a].p2p_peers
                    [peer_a]
                    .refcount
                    .saturating_add(1);
                self.engines[idx_b].p2p_peers[peer_b].refcount = self.engines[idx_b].p2p_peers
                    [peer_b]
                    .refcount
                    .saturating_add(1);
                return Some((peer_a as u8, peer_b as u8));
            }
        }
        let peer_a = self.engines[idx_a]
            .p2p_peers
            .iter()
            .position(|s| s.remote_gpu_id == 0)? as u8;
        let peer_b = self.engines[idx_b]
            .p2p_peers
            .iter()
            .position(|s| s.remote_gpu_id == 0)? as u8;

        let mask_a = self.nvlink_mask_between(gpu_a, gpu_b);
        let mask_b = self.nvlink_mask_between(gpu_b, gpu_a);
        let use_nvlink = mask_a != 0 && mask_b != 0;

        if use_nvlink {
            let apply_hshub =
                |eng: &mut LiveEngine, peer_id: u8, link_mask: u8| -> (u32, u32, u32) {
                    use nv_rs_core::gpu::nvlink_gv100 as nvl;
                    let mask = u32::from(link_mask & nvl::GV100_LINK_MASK);
                    let mut c0 = eng.rd32(u64::from(nvl::HSHUB_CONFIG0));
                    let mut c1 = eng.rd32(u64::from(nvl::HSHUB_CONFIG1));
                    let mut c2 = eng.rd32(u64::from(nvl::HSHUB_CONFIG2));
                    let c6 = eng.rd32(0x001f_bc18);
                    c0 &= !(1u32 << (16 + u32::from(peer_id)));
                    if peer_id < 4 {
                        let shift = u32::from(peer_id) * 8;
                        c1 = (c1 & !(0xffu32 << shift)) | (mask << shift);
                    } else {
                        let shift = u32::from(peer_id - 4) * 8;
                        c2 = (c2 & !(0xffu32 << shift)) | (mask << shift);
                    }
                    let rc = unsafe { nv_rs_runtime_request_hshub_update(eng.pci, c0, c1, c2, c6) };
                    if rc != 0 {
                        // Fallback direct write when PMU is not booted/enforcing priv level.
                        let _ = nvl::program_hshub_peer(eng, peer_id, link_mask);
                    }
                    let _ = nvl::set_use_nvlink_peer(eng, peer_id, true);
                    (
                        eng.rd32(u64::from(nvl::HSHUB_CONFIG0)),
                        eng.rd32(u64::from(nvl::HSHUB_CONFIG1)),
                        eng.rd32(u64::from(nvl::HSHUB_NUM_ACTIVE_LTCS)),
                    )
                };
            let (c0a, c1a, c2a) = apply_hshub(&mut self.engines[idx_a], peer_a, mask_a);
            let (c0b, c1b, c2b) = apply_hshub(&mut self.engines[idx_b], peer_b, mask_b);
            unsafe {
                nv_rs_nvlink_hshub_log(gpu_a, u32::from(peer_a), u32::from(mask_a), c0a, c1a, c2a);
                nv_rs_nvlink_hshub_log(gpu_b, u32::from(peer_b), u32::from(mask_b), c0b, c1b, c2b);
            }
        } else {
            Self::program_p2p_mailbox_one_way(
                &self.engines[idx_a],
                bar0_a,
                peer_a,
                &self.engines[idx_b],
                bar0_b,
                bar1_b,
                peer_b,
            );
            Self::program_p2p_mailbox_one_way(
                &self.engines[idx_b],
                bar0_b,
                peer_b,
                &self.engines[idx_a],
                bar0_a,
                bar1_a,
                peer_a,
            );
        }

        self.engines[idx_a].p2p_peers[peer_a as usize] = P2pPeerSlot {
            remote_gpu_id: gpu_b,
            remote_peer_id: peer_b,
            refcount: 1,
            is_nvlink: use_nvlink,
        };
        self.engines[idx_b].p2p_peers[peer_b as usize] = P2pPeerSlot {
            remote_gpu_id: gpu_a,
            remote_peer_id: peer_a,
            refcount: 1,
            is_nvlink: use_nvlink,
        };
        Some((peer_a, peer_b))
    }

    /// Decrements the refcount on the P2P Mailbox link between `gpu_a` and `gpu_b` and
    /// tears down both hardware slots (`_nv018452rm`) when the refcount reaches 0.
    #[inline(never)]
    pub fn teardown_p2p_mailbox(&mut self, gpu_a: u32, gpu_b: u32) {
        if gpu_a == 0 || gpu_b == 0 || gpu_a == gpu_b {
            return;
        }
        let Some(idx_a) = self
            .engines
            .iter()
            .position(|e| e.active && e.gpu_id == gpu_a)
        else {
            return;
        };
        let Some(idx_b) = self
            .engines
            .iter()
            .position(|e| e.active && e.gpu_id == gpu_b)
        else {
            return;
        };
        if let Some(peer_a) = self.engines[idx_a]
            .p2p_peers
            .iter()
            .position(|s| s.remote_gpu_id == gpu_b && s.refcount > 0)
        {
            let peer_b = self.engines[idx_a].p2p_peers[peer_a].remote_peer_id as usize;
            let new_rc = self.engines[idx_a].p2p_peers[peer_a]
                .refcount
                .saturating_sub(1);
            self.engines[idx_a].p2p_peers[peer_a].refcount = new_rc;
            if peer_b < 8 && self.engines[idx_b].p2p_peers[peer_b].remote_gpu_id == gpu_a {
                self.engines[idx_b].p2p_peers[peer_b].refcount = new_rc;
            }
            if new_rc == 0 {
                let clear_hshub = |eng: &mut LiveEngine, peer_id: u8| {
                    use nv_rs_core::gpu::nvlink_gv100 as nvl;
                    if peer_id >= 8 {
                        return;
                    }
                    let mut c0 = eng.rd32(u64::from(nvl::HSHUB_CONFIG0));
                    let mut c1 = eng.rd32(u64::from(nvl::HSHUB_CONFIG1));
                    let mut c2 = eng.rd32(u64::from(nvl::HSHUB_CONFIG2));
                    let c6 = eng.rd32(u64::from(nvl::HSHUB_CONFIG6));
                    c0 |= 1u32 << (16 + u32::from(peer_id));
                    if peer_id < 4 {
                        c1 &= !(0xffu32 << (u32::from(peer_id) * 8));
                    } else {
                        c2 &= !(0xffu32 << (u32::from(peer_id - 4) * 8));
                    }
                    let rc = unsafe { nv_rs_runtime_request_hshub_update(eng.pci, c0, c1, c2, c6) };
                    if rc != 0 {
                        nvl::clear_hshub_peer(eng, peer_id);
                    }
                };
                if self.engines[idx_a].p2p_peers[peer_a].is_nvlink {
                    clear_hshub(&mut self.engines[idx_a], peer_a as u8);
                } else {
                    self.engines[idx_a].destroy_p2p_mailbox_slot(peer_a as u8);
                }
                self.engines[idx_a].p2p_peers[peer_a] = P2pPeerSlot::empty();
                if peer_b < 8 && self.engines[idx_b].p2p_peers[peer_b].remote_gpu_id == gpu_a {
                    if self.engines[idx_b].p2p_peers[peer_b].is_nvlink {
                        clear_hshub(&mut self.engines[idx_b], peer_b as u8);
                    } else {
                        self.engines[idx_b].destroy_p2p_mailbox_slot(peer_b as u8);
                    }
                    self.engines[idx_b].p2p_peers[peer_b] = P2pPeerSlot::empty();
                }
            }
        }
    }

    #[inline(never)]
    pub fn clear_and_free(&mut self) {
        for eng in self.engines.iter_mut() {
            eng.clear_and_free();
        }
    }

    #[inline(never)]
    pub fn flush_gpu_tlb(&mut self, gpu_id: u32, pdb_phys: u64) {
        if pdb_phys == 0 {
            return;
        }
        if gpu_id != 0 {
            if let Some(eng) = self.by_gpu_mut(gpu_id) {
                eng.flush_tlb(pdb_phys);
            }
        } else {
            for eng in self.engines.iter_mut() {
                if eng.active {
                    eng.flush_tlb(pdb_phys);
                }
            }
        }
    }
}

impl Engine for LiveEnginePool {
    fn present(&self, gpu: u32) -> bool {
        self.by_gpu(gpu).is_some()
    }

    fn kernel_ids(&mut self, gpu: u32) -> KernelIds {
        match self.by_gpu_mut(gpu) {
            Some(e) => e.kernel_ids(gpu),
            None => KernelIds {
                channel_blocks: 0,
                groups: 0,
                channels: 0,
            },
        }
    }

    fn engine_runlist(&mut self, gpu: u32, engine: u32) -> Option<u32> {
        self.by_gpu_mut(gpu)?.engine_runlist(gpu, engine)
    }

    fn ramfc_policy(&mut self, gpu: u32) -> RamfcPolicy {
        match self.by_gpu_mut(gpu) {
            Some(e) => e.ramfc_policy(gpu),
            None => RamfcPolicy {
                flag_3f9: false,
                engine_mode_84c: Some(2),
                subdevice: 0,
            },
        }
    }

    fn timestamp(&mut self, gpu: u32) -> [u32; 2] {
        match self.by_gpu_mut(gpu) {
            Some(e) => e.timestamp(gpu),
            None => [0, 0],
        }
    }

    fn dummy_page(&mut self, gpu: u32) -> Option<u64> {
        self.by_gpu_mut(gpu)?.dummy_page(gpu)
    }

    fn method_buffers_alloc(&mut self, gpu: u32, group: u32) -> Result<[u64; RUNQUEUES], NvStatus> {
        match self.by_gpu_mut(gpu) {
            Some(e) => e.method_buffers_alloc(gpu, group),
            None => Err(status::INVALID_STATE),
        }
    }

    fn method_buffers_free(&mut self, gpu: u32, group: u32) {
        if let Some(e) = self.by_gpu_mut(gpu) {
            e.method_buffers_free(gpu, group);
        }
    }

    fn instance_alloc(&mut self, gpu: u32, channel: u32) -> Result<Instance, NvStatus> {
        match self.by_gpu_mut(gpu) {
            Some(e) => e.instance_alloc(gpu, channel),
            None => Err(status::INVALID_STATE),
        }
    }

    fn instance_free(&mut self, gpu: u32, channel: u32, instance: Instance) {
        if let Some(e) = self.by_gpu_mut(gpu) {
            e.instance_free(gpu, channel, instance);
        }
    }

    fn instance_begin(&mut self, gpu: u32, instance: Instance, phase: Phase) -> NvStatus {
        match self.by_gpu_mut(gpu) {
            Some(e) => e.instance_begin(gpu, instance, phase),
            None => status::INVALID_STATE,
        }
    }

    fn instance_end(&mut self, gpu: u32, instance: Instance, phase: Phase) {
        if let Some(e) = self.by_gpu_mut(gpu) {
            e.instance_end(gpu, instance, phase);
        }
    }

    fn instance_zero(&mut self, gpu: u32, instance: Instance, offset: u32, bytes: u32) -> NvStatus {
        match self.by_gpu_mut(gpu) {
            Some(e) => e.instance_zero(gpu, instance, offset, bytes),
            None => status::INVALID_STATE,
        }
    }

    fn instance_write(&mut self, gpu: u32, instance: Instance, words: &[(u32, u32)]) -> NvStatus {
        match self.by_gpu_mut(gpu) {
            Some(e) => e.instance_write(gpu, instance, words),
            None => status::INVALID_STATE,
        }
    }

    fn instance_write64(
        &mut self,
        gpu: u32,
        instance: Instance,
        offset: u32,
        value: u64,
    ) -> NvStatus {
        match self.by_gpu_mut(gpu) {
            Some(e) => e.instance_write64(gpu, instance, offset, value),
            None => status::INVALID_STATE,
        }
    }

    fn instance_flush(&mut self, gpu: u32, instance: Instance) {
        if let Some(e) = self.by_gpu_mut(gpu) {
            e.instance_flush(gpu, instance);
        }
    }

    fn instance_modify(
        &mut self,
        gpu: u32,
        instance: Instance,
        offset: u32,
        clear: u32,
        set: u32,
    ) -> NvStatus {
        match self.by_gpu_mut(gpu) {
            Some(e) => e.instance_modify(gpu, instance, offset, clear, set),
            None => status::INVALID_STATE,
        }
    }

    fn userd_clear(&mut self, gpu: u32, address: u64, bytes: u32) -> NvStatus {
        match self.by_gpu_mut(gpu) {
            Some(e) => e.userd_clear(gpu, address, bytes),
            None => status::INVALID_STATE,
        }
    }

    fn bind(&mut self, gpu: u32, channel: u32, word: u32) -> NvStatus {
        match self.by_gpu_mut(gpu) {
            Some(e) => e.bind(gpu, channel, word),
            None => status::INVALID_STATE,
        }
    }

    fn enable(&mut self, gpu: u32, channel: u32) -> NvStatus {
        match self.by_gpu_mut(gpu) {
            Some(e) => e.enable(gpu, channel),
            None => status::INVALID_STATE,
        }
    }

    fn disable(&mut self, gpu: u32, channel: u32) -> NvStatus {
        match self.by_gpu_mut(gpu) {
            Some(e) => e.disable(gpu, channel),
            None => status::INVALID_STATE,
        }
    }

    fn channel_idle(&mut self, gpu: u32, channel: u32) {
        if let Some(e) = self.by_gpu_mut(gpu) {
            e.channel_idle(gpu, channel);
        }
    }

    fn unbind(&mut self, gpu: u32, channel: u32) -> NvStatus {
        match self.by_gpu_mut(gpu) {
            Some(e) => e.unbind(gpu, channel),
            None => status::INVALID_STATE,
        }
    }

    fn channel_status(&mut self, gpu: u32, channel: u32) -> u32 {
        match self.by_gpu_mut(gpu) {
            Some(e) => e.channel_status(gpu, channel),
            None => 0,
        }
    }

    fn bus_flush(&mut self, gpu: u32) {
        if let Some(e) = self.by_gpu_mut(gpu) {
            e.bus_flush(gpu);
        }
    }

    fn runlist_flush(&mut self, gpu: u32) {
        if let Some(e) = self.by_gpu_mut(gpu) {
            e.runlist_flush(gpu);
        }
    }

    fn runlist_begin(&mut self, gpu: u32, runlist: u32) -> NvStatus {
        match self.by_gpu_mut(gpu) {
            Some(e) => e.runlist_begin(gpu, runlist),
            None => status::INVALID_STATE,
        }
    }

    fn runlist_group(&mut self, gpu: u32, header: [u32; 4]) -> NvStatus {
        match self.by_gpu_mut(gpu) {
            Some(e) => e.runlist_group(gpu, header),
            None => status::INVALID_STATE,
        }
    }

    fn runlist_channel(&mut self, gpu: u32, entry: [u32; 4]) -> NvStatus {
        match self.by_gpu_mut(gpu) {
            Some(e) => e.runlist_channel(gpu, entry),
            None => status::INVALID_STATE,
        }
    }

    fn channel_scheduled(
        &mut self,
        gpu: u32,
        runlist: u32,
        tsg: u32,
        chid: u32,
        instance: Instance,
    ) {
        if let Some(e) = self.by_gpu_mut(gpu) {
            e.channel_scheduled(gpu, runlist, tsg, chid, instance);
        }
    }

    fn runlist_submit(&mut self, gpu: u32, runlist: u32) -> NvStatus {
        match self.by_gpu_mut(gpu) {
            Some(e) => e.runlist_submit(gpu, runlist),
            None => status::INVALID_STATE,
        }
    }

    fn timeslice_fields(&mut self, gpu: u32, microseconds: u64) -> Result<(u8, u8), NvStatus> {
        match self.by_gpu_mut(gpu) {
            Some(e) => e.timeslice_fields(gpu, microseconds),
            None => Err(status::INVALID_STATE),
        }
    }

    fn set_timeslice(
        &mut self,
        gpu: u32,
        runlist: Option<u32>,
        group: u32,
        microseconds: u64,
    ) -> NvStatus {
        match self.by_gpu_mut(gpu) {
            Some(e) => e.set_timeslice(gpu, runlist, group, microseconds),
            None => status::INVALID_STATE,
        }
    }

    fn preempt_group(
        &mut self,
        gpu: u32,
        group: u32,
        wait: bool,
        timeout_us: Option<u32>,
    ) -> NvStatus {
        match self.by_gpu_mut(gpu) {
            Some(e) => e.preempt_group(gpu, group, wait, timeout_us),
            None => status::INVALID_STATE,
        }
    }

    fn video_notify_begin(&mut self, gpu: u32, address: u64, size: u64) -> NvStatus {
        match self.by_gpu_mut(gpu) {
            Some(e) => e.video_notify_begin(gpu, address, size),
            None => status::INVALID_STATE,
        }
    }

    fn video_notify_write(
        &mut self,
        gpu: u32,
        address: u64,
        offset: u64,
        bytes: &[u8],
    ) -> NvStatus {
        match self.by_gpu_mut(gpu) {
            Some(e) => e.video_notify_write(gpu, address, offset, bytes),
            None => status::INVALID_STATE,
        }
    }

    fn video_notify_end(&mut self, gpu: u32, address: u64) {
        if let Some(e) = self.by_gpu_mut(gpu) {
            e.video_notify_end(gpu, address);
        }
    }

    fn video_object_alloc(
        &mut self,
        gpu: u32,
        channel: u32,
        runlist: u32,
        instance: Instance,
        class: u32,
    ) -> NvStatus {
        match self.by_gpu_mut(gpu) {
            Some(e) => e.video_object_alloc(gpu, channel, runlist, instance, class),
            None => status::OK,
        }
    }
    fn gr_object_alloc(&mut self, gpu: u32, object: &GrObject) -> NvStatus {
        match self.by_gpu_mut(gpu) {
            Some(e) => e.gr_object_alloc(gpu, object),
            None => status::INVALID_STATE,
        }
    }

    fn gr_object_free(&mut self, gpu: u32, object: &GrObject) {
        if let Some(e) = self.by_gpu_mut(gpu) {
            e.gr_object_free(gpu, object);
        }
    }

    fn gr_context_buffers(
        &mut self,
        gpu: u32,
        group: u32,
        buffers: &mut [ContextBuffer; CONTEXT_BUFFERS],
    ) -> Result<usize, NvStatus> {
        match self.by_gpu_mut(gpu) {
            Some(e) => e.gr_context_buffers(gpu, group, buffers),
            None => Err(status::INVALID_STATE),
        }
    }

    fn promote_ctx(
        &mut self,
        gpu: u32,
        group: u32,
        channel: u32,
        instance: Instance,
        entries: &[PromoteEntry],
    ) -> NvStatus {
        match self.by_gpu_mut(gpu) {
            Some(e) => e.promote_ctx(gpu, group, channel, instance, entries),
            None => status::INVALID_STATE,
        }
    }

    fn evict_ctx(&mut self, gpu: u32, group: u32, channel: u32, instance: Instance) -> NvStatus {
        match self.by_gpu_mut(gpu) {
            Some(e) => e.evict_ctx(gpu, group, channel, instance),
            None => status::INVALID_STATE,
        }
    }

    fn scrub_video_memory(
        &mut self,
        gpu: u32,
        offset: u64,
        bytes: u64,
        runlists: &dyn RunlistOwner,
    ) -> NvStatus {
        match self.by_gpu_mut(gpu) {
            Some(e) => e.scrub_video_memory(gpu, offset, bytes, runlists),
            None => status::OK,
        }
    }

    fn p2p_mailbox_setup(
        &mut self,
        gpu_a: u32,
        bar0_a: u64,
        bar1_a: u64,
        gpu_b: u32,
        bar0_b: u64,
        bar1_b: u64,
    ) -> Option<(u8, u8)> {
        self.setup_p2p_mailbox(gpu_a, bar0_a, bar1_a, gpu_b, bar0_b, bar1_b)
    }

    fn p2p_mailbox_teardown(&mut self, gpu_a: u32, gpu_b: u32) {
        self.teardown_p2p_mailbox(gpu_a, gpu_b);
    }

    fn default_page_dir(&mut self, gpu: u32) -> Option<u64> {
        self.by_gpu_mut(gpu).and_then(|e| e.default_page_dir(gpu))
    }

    fn map_default_sysmem(
        &mut self,
        gpu: u32,
        va: u64,
        os_token: u64,
        start_page: u64,
        page_count: u64,
    ) -> NvStatus {
        match self.by_gpu_mut(gpu) {
            Some(e) => e.map_default_sysmem(gpu, va, os_token, start_page, page_count),
            None => status::OK,
        }
    }

    fn map_default_vram(
        &mut self,
        gpu: u32,
        va: u64,
        vram_phys: u64,
        size: u64,
        pte_kind: u8,
    ) -> NvStatus {
        match self.by_gpu_mut(gpu) {
            Some(e) => e.map_default_vram(gpu, va, vram_phys, size, pte_kind),
            None => status::OK,
        }
    }
}
