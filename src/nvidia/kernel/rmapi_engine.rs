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
use core::sync::atomic::{AtomicPtr, AtomicU32, AtomicU64, Ordering};
use nv_rs_abi::NvStatus;
use nv_rs_core::gpu::chip_arch::ArchFamily;
use nv_rs_core::gpu::cilp_preempt::ComputePreemptMode;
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
    fn nv_rs_pci_bar0_fill32(pci: *mut c_void, offset: u64, value: u32, count: u32) -> i32;
    fn nv_rs_rmapi_kvzalloc(size: usize) -> *mut c_void;
    fn nv_rs_rmapi_kvfree(ptr: *mut c_void);
    fn nv_rs_pci_read32_irq(pci: *mut c_void, offset: u64, value: *mut u32) -> i32;
    fn nv_rs_pci_write32_irq(pci: *mut c_void, offset: u64, value: u32) -> i32;
    fn nv_rs_pci_bar1_map(pci: *mut c_void, offset: u64, bytes: u64) -> i32;
    fn nv_rs_pci_bar1_unmap(pci: *mut c_void);
    fn nv_rs_pci_bar1_read32(pci: *mut c_void, offset: u64, value: *mut u32) -> i32;
    fn nv_rs_pci_bar1_write32(pci: *mut c_void, offset: u64, value: u32) -> i32;
    fn nv_rs_rmapi_userd_block_available(gpu_id: u32, block: u32, owner: u64) -> bool;
    fn nv_rs_pci_bar1_bytes(pci: *mut c_void, bytes: *mut u64) -> i32;
    fn nv_rs_bringup_note(pci: *mut c_void, code: u32, value: u32);
    fn nv_rs_vram_arena_full_log(pci: *mut c_void, used_kib: u32, left_kib: u32, request: u32);
    fn nv_rs_dmesg_line(line: *const u8);
    fn nv_rs_os_busy_us(microseconds: u32);
    fn nv_rs_pascal_tlb_ack() -> u32;
    fn nv_rs_gp100_cilp() -> u32;
    fn nv_rs_os_schedule_tick();
    fn nv_rs_live_pci_irq() -> bool;
    fn nv_rs_xid_like_log(pci: *mut c_void, kind: u32, a: u32, b: u32, c: u32, d: u32, e: u32, f: u32);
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
    fn nv_rs_runtime_request_clock(
        pci: *mut c_void,
        client: u32,
        handle: u32,
        flags: u32,
        duration: u32,
        destroy: bool,
    ) -> u32;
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
/// Internal VRAM arena of the legacy Pascal path (`alloc_vram`, a bump allocator, 4 KiB pages
/// recycled through `arena_pages`;
/// GP100: `[fb - 512 MiB, WPR shadow)`, 384 MiB on a 16 GiB card). Values are bytes, saturated
/// to 32 bits. While running, the pair 0x0400/0x0401 each time the use crosses a new 8 MiB
/// boundary: bytes used (top minus cursor), bytes left (cursor minus floor).
const NOTE_ARENA_USED: u32 = 0x4c47_0400;
const NOTE_ARENA_LEFT: u32 = 0x4c47_0401;
/// At engine teardown (`deactivate`): bytes used, bytes left, failed `alloc_vram` calls.
const NOTE_ARENA_END_USED: u32 = 0x4c47_0402;
const NOTE_ARENA_END_LEFT: u32 = 0x4c47_0403;
const NOTE_ARENA_END_FAILED: u32 = 0x4c47_0404;
/// The first failed `alloc_vram` of this engine since module load: the bytes asked for
/// (with the kernel warning from `nv_rs_vram_arena_full_log`).
const NOTE_ARENA_FULL: u32 = 0x4c47_0405;
/// Bytes used at the end of `activate_legacy`: the fixed cost of the activation (USERD pool
/// and its BAR1 tables, dummy page, runlist buffers). `used` minus this is growth.
const NOTE_ARENA_FIXED: u32 = 0x4c47_0406;
/// Free list of 4 KiB arena pages (instance blocks, method buffers;
/// `nv_rs_core::mmu::arena_pages`), page counts of this activation: given back after a
/// proven teardown, handed out again, kept out of use because the teardown was not proven,
/// refused by the list (full, or not a page of this arena). Each on its first event and
/// every 256th (`arena_pages::NOTE_STEP`), and all four again at teardown.
const NOTE_ARENA_PAGES_FREED: u32 = 0x4c47_0407;
const NOTE_ARENA_PAGES_REUSED: u32 = 0x4c47_0408;
const NOTE_ARENA_PAGES_LEAKED: u32 = 0x4c47_0409;
const NOTE_ARENA_PAGES_DROPPED: u32 = 0x4c47_040a;
/// GR context buffers (one per group, `tsg_gr_ctxs`) kept out of use in this activation
/// because their group's teardown was not proven (the method buffers' `reusable` was false).
/// First event and every 256th, and again at teardown when not 0. (0x4c47_040b is the
/// `gp100_vram_reserve` note in `adapter_start`.)
const NOTE_GR_CTX_KEPT: u32 = 0x4c47_040c;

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
const NOTE_GM10X_FLUSH_PAGE: u32 = 0x4747_00fa; // sysmem flush page not programmed: error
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
// GP107 _nv033715rm writes the compute mode in the FECS MAIN header.
const GP107_MAIN_COMPUTE_PREEMPTION_OFFSET: u64 = 0x84;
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

/// Per-TSG copy of the golden GR MAIN context buffer in VRAM (`_nv033210rm`). A slot whose
/// group's teardown was not proven is `kept` and never taken again in this activation.
pub type TsgGrCtx = nv_rs_core::mmu::arena_pages::GrCtxSlot;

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

    /// GP100 brings up no video engine (`ChipId::rejects_video_engine`).
    pub const fn gp100_rejects_video_engine(self, engine: u32) -> bool {
        match self {
            Self::Pascal(chip) => chip.rejects_video_engine(engine),
            _ => false,
        }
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
    nv_rs_core::mmu::vram::gv100_vram_window(vram_usable)
}

#[derive(Clone, Copy)]
struct PascalUserdBar1 {
    data: u64,
    bytes: u64,
    previous_block: u32,
    previous_userd: u32,
    programmed_block: u32,
    programmed_userd: u32,
    ready: bool,
}

/// Host-RAM shadow of the immutable Pascal FECS-saved golden GR context image.
/// Backed by `nv_rs_rmapi_kvzalloc` / `nv_rs_rmapi_kvfree`.
pub struct GoldenShadow {
    ptr: *mut u32,
    words: usize,
    source_vram: u64,
}

impl GoldenShadow {
    pub const fn empty() -> Self {
        Self {
            ptr: core::ptr::null_mut(),
            words: 0,
            source_vram: 0,
        }
    }

    pub fn clear_and_free(&mut self) {
        if !self.ptr.is_null() {
            // SAFETY: `self.ptr` was allocated by `nv_rs_rmapi_kvzalloc`.
            unsafe { nv_rs_rmapi_kvfree(self.ptr.cast()) };
        }
        self.ptr = core::ptr::null_mut();
        self.words = 0;
        self.source_vram = 0;
    }

    #[inline(never)]
    pub fn populate_from_bytes(&mut self, source_vram: u64, bytes: &[u8]) -> bool {
        self.clear_and_free();
        if source_vram == 0 || source_vram & 3 != 0 || bytes.is_empty() || bytes.len() & 3 != 0 {
            return false;
        }
        let word_count = bytes.len() / 4;
        // SAFETY: `nv_rs_rmapi_kvzalloc` returns zeroed `kvzalloc` memory or NULL on OOM.
        let raw = unsafe { nv_rs_rmapi_kvzalloc(bytes.len()) };
        if raw.is_null() {
            return false;
        }
        if (raw as usize) & (core::mem::align_of::<u32>() - 1) != 0 {
            unsafe { nv_rs_rmapi_kvfree(raw) };
            return false;
        }
        let dst = raw.cast::<u32>();
        for i in 0..word_count {
            let off = i * 4;
            let word =
                u32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]]);
            // Volatile word store avoids LLVM `memcpy` GOT relocations and SIMD.
            unsafe { core::ptr::write_volatile(dst.add(i), word) };
        }
        self.ptr = dst;
        self.words = word_count;
        self.source_vram = source_vram;
        true
    }

    #[inline]
    pub fn words_for(&self, src: u64, bytes: u64) -> Option<&[u32]> {
        if self.ptr.is_null() || self.words == 0 || self.source_vram == 0 {
            return None;
        }
        let expected_bytes = (self.words as u64).checked_mul(4)?;
        if src != self.source_vram || bytes != expected_bytes {
            return None;
        }
        // SAFETY: `self.ptr` points to `self.words` initialized `u32` elements
        // allocated by `nv_rs_rmapi_kvzalloc` and verified 4-byte aligned.
        Some(unsafe { core::slice::from_raw_parts(self.ptr, self.words) })
    }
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
    pub bar1_identity_bytes: u64,
    pascal_userd_bar1: Option<PascalUserdBar1>,
    pub num_channels: u32,
    /// Top-down internal VRAM allocator (instance blocks, dummy page, runlists).
    pub vram_cursor: u64,
    pub vram_floor: u64,
    /// End of what `flush_tlb` takes as video memory: `[vram_floor, vram_end)` holds the arena
    /// and everything above it up to the top of VRAM (legacy: the usable VRAM size; GV100: the
    /// 512 MiB window from the floor, as before).
    pub vram_end: u64,
    pub dummy_page: u64,
    /// Lazily-allocated GV100 MMU v2 root page directory (`PDE3`) for the RM-managed
    /// default VA space (used by `libnvcuvid.so.1` / `libnvidia-encode.so.1` channels).
    pub rm_default_pdb: u64,
    /// True if the most recent failed default-space map could not confirm rollback of written PTEs.
    pub last_map_unconfirmed: bool,
    /// True if the most recent failed default-space map wrote at least one PTE before failing
    /// (even when prefix rollback succeeded and cleared/sparsified those PTEs).
    pub last_map_touched_ptes: bool,
    /// Two alternating runlist VRAM buffers per runlist `[runlist][buf_idx]`.
    pub runlist_bufs: [[u64; 2]; MAX_RUNLISTS],
    pub runlist_flip: [u8; MAX_RUNLISTS],
    pub runlist_pending: [[bool; 2]; MAX_RUNLISTS],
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
    /// Host-RAM shadow of the immutable Pascal FECS-saved golden GR context image.
    golden_shadow: GoldenShadow,
    gp107_graphics: Option<crate::gp107_firmware::Gp107RuntimeResources>,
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
    /// `uvm_pt_vidmem`: the activation this engine is in (a fresh number on every
    /// `activate_legacy`), so VRAM page-table pages kept for reuse are never handed out
    /// across a re-activation that reset the VRAM allocator.
    pub uvm_pt_epoch: u32,
    /// Use of the internal VRAM arena on the legacy Pascal path (notes 0x4c47_0400..0406).
    arena: nv_rs_core::mmu::vram::ArenaWatch,
    /// 4 KiB arena pages given back by proven channel and group teardowns (notes
    /// 0x4c47_0407..040a). Open only between `activate_legacy` and `deactivate`, tagged with
    /// [`Self::uvm_pt_epoch`]. A release carries the epoch its owner recorded at allocation
    /// (`Engine::arena_epoch`), so a page of an earlier activation is refused.
    arena_pages: nv_rs_core::mmu::arena_pages::PageFreeList,
    /// GR context slots kept out of use in this activation (note 0x4c47_040c).
    gr_ctx_kept: u32,
    /// `gp100_cilp`: contexts whose save counters were noted at teardown in this activation.
    cilp_teardown_notes: u32,
    /// `gp100_cilp`: FECS CTXSW_INTR1 (CILP save done) interrupts cleared in this activation.
    cilp_fecs_intr1: u32,
}

/// Source of [`LiveEngine::uvm_pt_epoch`]; 0 is never handed out.
static UVM_PT_EPOCH: AtomicU32 = AtomicU32::new(0);

impl LiveEngine {
    pub const fn new() -> Self {
        Self {
            active: false,
            gpu_id: 0,
            pci: core::ptr::null_mut(),
            arch_mode: EngineArchMode::VoltaGv100,
            bar1_identity_base: 0,
            bar1_identity_bytes: 0,
            pascal_userd_bar1: None,
            num_channels: 0x1000,
            vram_cursor: 0x7_fd00_0000,
            vram_floor: 0x7_e000_0000,
            vram_end: 0x8_0000_0000,
            dummy_page: 0,
            rm_default_pdb: 0,
            last_map_unconfirmed: false,
            last_map_touched_ptes: false,
            runlist_bufs: [[0; 2]; MAX_RUNLISTS],
            runlist_flip: [0; MAX_RUNLISTS],
            runlist_pending: [[false; 2]; MAX_RUNLISTS],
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
            golden_shadow: GoldenShadow::empty(),
            gp107_graphics: None,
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
            uvm_pt_epoch: 0,
            arena: nv_rs_core::mmu::vram::ArenaWatch::new(),
            arena_pages: nv_rs_core::mmu::arena_pages::PageFreeList::new(),
            gr_ctx_kept: 0,
            cilp_teardown_notes: 0,
            cilp_fecs_intr1: 0,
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
        self.golden_shadow.clear_and_free();
        self.tsg_gr_ctxs.clear_and_free();
        self.tracked_tsgs.clear_and_free();
        self.tracked_channels.clear_and_free();
        self.vram_holes.clear_and_free();
        for rl in self.uvm_rl_entries.iter_mut() {
            rl.clear_and_free();
        }
    }

    /// Points `NV_PFB_NISO_FLUSH_SYSMEM_ADDR` (`0x100c10`, address >> 8) at a coherent page this
    /// binding owns, as `kmemsysProgramSysmemFlushBuffer_GM107` does (one register, the address
    /// below 40 bits; see `ga10x_gsp::setup_sysmem_flush`). Without it a GM10x die keeps the page
    /// the stock warm-up programmed and freed: each sysmem flush then reads freed memory, and in a
    /// translated IOMMU domain faults (`DMAR ... PTE Read access is not set`, 2026-12-19).
    /// Best effort: a failed allocation leaves the register as it was and says so.
    #[inline(never)]
    fn program_gm10x_sysmem_flush(&mut self) {
        unsafe extern "C" {
            fn nv_rs_pci_flush_page(pci: *mut c_void, dma_out: *mut u64) -> i32;
        }
        let mut dma = 0u64;
        let error = unsafe { nv_rs_pci_flush_page(self.pci, &mut dma) };
        if error != 0 || dma >> 40 != 0 {
            unsafe { nv_rs_bringup_note(self.pci, NOTE_GM10X_FLUSH_PAGE, error as u32) };
            return;
        }
        self.wr32(0x10_0c10, (dma >> 8) as u32);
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

    fn pci_read32_checked(&self, offset: u64) -> Result<u32, NvStatus> {
        if self.pci.is_null() {
            return Err(status::INVALID_STATE);
        }
        let mut val = 0u32;
        if unsafe { nv_rs_pci_read32(self.pci, offset, &mut val) } != 0 {
            return Err(status::INVALID_STATE);
        }
        Ok(val)
    }

    fn pci_write32_checked(&self, offset: u64, val: u32) -> Result<(), NvStatus> {
        if self.pci.is_null() {
            return Err(status::INVALID_STATE);
        }
        if unsafe { nv_rs_pci_write32(self.pci, offset, val) } != 0 {
            return Err(status::INVALID_STATE);
        }
        Ok(())
    }

    fn pramin_read64_checked(&self, phys: u64) -> Result<u64, NvStatus> {
        let saved = self.pci_read32_checked(PRAMIN_WIN_REG)?;
        if saved == u32::MAX {
            return Err(status::INVALID_STATE);
        }
        let win_lo = (phys >> 16) as u32;
        let win_hi = ((phys + 4) >> 16) as u32;
        let res = (|| {
            self.pci_write32_checked(PRAMIN_WIN_REG, win_lo)?;
            let lo = self.pci_read32_checked(PRAMIN_BASE + (phys & 0xffff))?;
            if win_hi != win_lo {
                self.pci_write32_checked(PRAMIN_WIN_REG, win_hi)?;
            }
            let hi = self.pci_read32_checked(PRAMIN_BASE + ((phys + 4) & 0xffff))?;
            Ok(u64::from(lo) | (u64::from(hi) << 32))
        })();
        let restore = self.pci_write32_checked(PRAMIN_WIN_REG, saved);
        let val = res?;
        restore?;
        Ok(val)
    }

    fn pramin_write64_checked(&self, phys: u64, val: u64) -> Result<(), (NvStatus, bool)> {
        let saved = self
            .pci_read32_checked(PRAMIN_WIN_REG)
            .map_err(|st| (st, false))?;
        if saved == u32::MAX {
            return Err((status::INVALID_STATE, false));
        }
        let win_lo = (phys >> 16) as u32;
        let win_hi = ((phys + 4) >> 16) as u32;
        let mut may_have_stored = false;
        let res = (|| {
            self.pci_write32_checked(PRAMIN_WIN_REG, win_lo)?;
            may_have_stored = true;
            self.pci_write32_checked(PRAMIN_BASE + (phys & 0xffff), val as u32)?;
            if win_hi != win_lo {
                self.pci_write32_checked(PRAMIN_WIN_REG, win_hi)?;
            }
            self.pci_write32_checked(PRAMIN_BASE + ((phys + 4) & 0xffff), (val >> 32) as u32)
        })();
        let restore = self.pci_write32_checked(PRAMIN_WIN_REG, saved);
        if let Err(st) = res {
            return Err((st, may_have_stored));
        }
        restore.map_err(|st| (st, true))
    }

    fn pramin_zero_checked(&self, phys: u64, bytes: u64) -> Result<(), NvStatus> {
        let saved = self.pci_read32_checked(PRAMIN_WIN_REG)?;
        if saved == u32::MAX {
            return Err(status::INVALID_STATE);
        }
        let res = (|| {
            let mut off = 0u64;
            let mut cur_win = u32::MAX;
            while off < bytes {
                let addr = phys + off;
                let win = (addr >> 16) as u32;
                if win != cur_win {
                    self.pci_write32_checked(PRAMIN_WIN_REG, win)?;
                    cur_win = win;
                }
                self.pci_write32_checked(PRAMIN_BASE + (addr & 0xffff), 0)?;
                off += 4;
            }
            Ok(())
        })();
        let restore = self.pci_write32_checked(PRAMIN_WIN_REG, saved);
        res?;
        restore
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
        let next = match self.vram_cursor.checked_sub(bytes) {
            Some(next) if next & !(align - 1) >= self.vram_floor => next & !(align - 1),
            _ => {
                self.arena_failed(bytes);
                return None;
            }
        };
        self.vram_cursor = next;
        if let Some((used, left)) = self.arena.allocated(next) {
            use nv_rs_core::mmu::vram::note_bytes;
            unsafe {
                nv_rs_bringup_note(self.pci, NOTE_ARENA_USED, note_bytes(used));
                nv_rs_bringup_note(self.pci, NOTE_ARENA_LEFT, note_bytes(left));
            }
        }
        Some(next)
    }

    /// A failed `alloc_vram`: counted; the first one since module load (on a watched arena)
    /// gives the note and the kernel warning that the arena is full.
    #[cold]
    #[inline(never)]
    fn arena_failed(&mut self, bytes: u64) {
        if !self.arena.failed() {
            return;
        }
        use nv_rs_core::mmu::vram::note_bytes;
        let (used, left) = self.arena.usage(self.vram_cursor);
        unsafe {
            nv_rs_bringup_note(self.pci, NOTE_ARENA_FULL, note_bytes(bytes));
            nv_rs_vram_arena_full_log(
                self.pci,
                note_bytes(used >> 10),
                note_bytes(left >> 10),
                note_bytes(bytes),
            );
        }
    }

    /// Teardown notes of the internal arena (0x4c47_0402..0404, 0407..040a), once per
    /// activation. The page free list is closed here (and stays closed when nothing watched).
    fn note_arena_end(&mut self) {
        let pages = self.arena_pages.counts();
        self.arena_pages.close();
        if !self.arena.watching() {
            return;
        }
        use nv_rs_core::mmu::vram::note_bytes;
        let (used, left) = self.arena.usage(self.vram_cursor);
        unsafe {
            nv_rs_bringup_note(self.pci, NOTE_ARENA_END_USED, note_bytes(used));
            nv_rs_bringup_note(self.pci, NOTE_ARENA_END_LEFT, note_bytes(left));
            nv_rs_bringup_note(self.pci, NOTE_ARENA_END_FAILED, self.arena.failures());
            nv_rs_bringup_note(self.pci, NOTE_ARENA_PAGES_FREED, pages.freed);
            nv_rs_bringup_note(self.pci, NOTE_ARENA_PAGES_REUSED, pages.reused);
            nv_rs_bringup_note(self.pci, NOTE_ARENA_PAGES_LEAKED, pages.leaked);
            nv_rs_bringup_note(self.pci, NOTE_ARENA_PAGES_DROPPED, pages.dropped);
            if self.gr_ctx_kept != 0 {
                nv_rs_bringup_note(self.pci, NOTE_GR_CTX_KEPT, self.gr_ctx_kept);
            }
        }
        let floor = self.vram_floor;
        self.arena.start(0, floor);
    }

    /// One 4 KiB arena page for an instance block or a method buffer: a page given back by a
    /// proven teardown of this activation first, else a fresh page from `alloc_vram`. Either
    /// way the caller zeroes it before use (the arena never zeroes a page itself).
    fn alloc_arena_page(&mut self) -> Option<u64> {
        let before = self.arena_pages.counts().reused;
        if let Some(page) = self.arena_pages.pop(self.uvm_pt_epoch) {
            let after = self.arena_pages.counts().reused;
            self.note_arena_pages(NOTE_ARENA_PAGES_REUSED, before, after);
            return Some(page);
        }
        self.alloc_vram(0x1000, 0x1000)
    }

    /// Gives back a page from `alloc_arena_page` once its owner is gone. `reusable`: the
    /// teardown proved the GPU can no longer reach it; otherwise it is kept out of use (leaked
    /// as before the free list) and counted. `epoch`: the activation the page was allocated
    /// in, as its owner recorded it (`Engine::arena_epoch`); a page of an earlier activation
    /// is refused by the list (counted as dropped) and never handed out. Never allocates.
    fn release_arena_page(&mut self, page: u64, reusable: bool, epoch: u32) {
        use nv_rs_core::mmu::arena_pages::Refused;
        if page == 0 {
            return;
        }
        let counts = self.arena_pages.counts();
        if !reusable {
            self.arena_pages.leak(1);
            let after = self.arena_pages.counts().leaked;
            self.note_arena_pages(NOTE_ARENA_PAGES_LEAKED, counts.leaked, after);
            return;
        }
        match self.arena_pages.push(epoch, page, self.vram_cursor) {
            Ok(()) => {
                let after = self.arena_pages.counts().freed;
                self.note_arena_pages(NOTE_ARENA_PAGES_FREED, counts.freed, after);
            }
            // A closed list (GV100, or after teardown) keeps today's behaviour silently.
            Err(Refused::Closed) => {}
            Err(_) => {
                let after = self.arena_pages.counts().dropped;
                self.note_arena_pages(NOTE_ARENA_PAGES_DROPPED, counts.dropped, after);
            }
        }
    }

    /// Undoes the takes of one multi-step allocation after a later step failed. `saved`: the
    /// cursor before the call's first take; `left`: the cursor right after its last successful
    /// take (`saved` if none). The cursor goes back only if it is still at `left`: the
    /// stock-UVM interface entry points (`nv_rs_rm_api_lock`) and the RM ioctls
    /// (`nv_rs_rmapi_lock`) allocate here under different mutexes, so another call may have
    /// taken pages below ours in between, and restoring `saved` would hand them out twice.
    /// Then the call's pages stay unused and count as leaked (note 0x4c47_0409).
    #[cold]
    #[inline(never)]
    fn arena_rollback(&mut self, saved: u64, left: u64) {
        use nv_rs_core::mmu::arena_pages::{Rollback, rollback};
        match rollback(saved, left, self.vram_cursor) {
            Rollback::Restore(cursor) => self.vram_cursor = cursor,
            Rollback::Leak(0) => {}
            Rollback::Leak(pages) => {
                let before = self.arena_pages.counts().leaked;
                self.arena_pages.leak(pages);
                let after = self.arena_pages.counts().leaked;
                self.note_arena_pages(NOTE_ARENA_PAGES_LEAKED, before, after);
            }
        }
    }

    /// An unproven group teardown: its GR context slot is kept out of use for the rest of the
    /// activation (the next group gets another buffer) and counted (note 0x4c47_040c).
    #[cold]
    #[inline(never)]
    fn keep_gr_ctx(&mut self, group: u32) {
        let kept = nv_rs_core::mmu::arena_pages::gr_ctx_release(
            self.tsg_gr_ctxs.as_mut_slice(),
            group,
            false,
        );
        if kept != 0 {
            let before = self.gr_ctx_kept;
            self.gr_ctx_kept = before.saturating_add(kept);
            self.note_arena_pages(NOTE_GR_CTX_KEPT, before, self.gr_ctx_kept);
        }
    }

    fn note_arena_pages(&self, code: u32, before: u32, after: u32) {
        if self.arena.watching() && nv_rs_core::mmu::arena_pages::note_due(before, after) {
            unsafe { nv_rs_bringup_note(self.pci, code, after) };
        }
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
            let _ = self.flush_tlb(hole.root);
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
        if matches!(self.arch_mode, EngineArchMode::Pascal(_))
            && self.pramin_zero_fill(phys, bytes)
        {
            return;
        }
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

    /// `pramin_zero` on Pascal: the same zero stores in the same order, one block fill
    /// (`nv_rs_pci_bar0_fill32`, a `writel` loop under the same lock) per 64 KiB window in
    /// place of one call per word. False, with nothing written, when the range cannot be
    /// split into window spans; the word loop then does it. A failed fill is redone word by
    /// word, as the word loop would have written it.
    fn pramin_zero_fill(&self, phys: u64, bytes: u64) -> bool {
        let Ok(spans) = nv_rs_core::gpu::pramin_plan::PraminWindowSpanIter::new(phys, bytes) else {
            return false;
        };
        let saved = self.rd32(PRAMIN_WIN_REG);
        for span in spans {
            self.wr32(PRAMIN_WIN_REG, span.window);
            let base = PRAMIN_BASE + u64::from(span.win_offset);
            if self.fill_pascal_bar0(base, 0, span.word_count).is_err() {
                for index in 0..u64::from(span.word_count) {
                    self.wr32(base + index * 4, 0);
                }
            }
        }
        self.wr32(PRAMIN_WIN_REG, saved);
        true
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
    pub fn uvm_create_vas(&mut self) -> Result<Option<(u64, u64)>, NvStatus> {
        if !self.active || self.pci.is_null() {
            return Ok(None);
        }
        // A full arena is an error. Nothing points at the pages of this call yet, so they come
        // back, unless another allocator moved the cursor in between (the stock-UVM interface
        // path does not hold the RM ioctl lock): then they stay unused (`arena_rollback`).
        let saved = self.vram_cursor;
        let mut left = saved;
        let mut take = |engine: &mut Self, bytes: u64| match engine.alloc_vram(bytes, 0x1000) {
            Some(page) => {
                // `alloc_vram` leaves the cursor at the page it returns.
                left = page;
                Ok(page)
            }
            None => {
                engine.arena_rollback(saved, left);
                Err(status::NO_MEMORY)
            }
        };
        if self.arch_mode.is_maxwell() {
            // Maxwell MMU v1: 2-level 40-bit VA, 8-byte dual PDE table (16 KiB = 2048 PDEs,
            // covering VA < 2048 << (big_page_shift + 10) — 128 GiB at 64 KiB big pages,
            // 256 GiB at 128 KiB — past any VA in use). The PDE *index* is walked with
            // the hardware big-page shift in `uvm_map_range`.
            let pde = take(self, 0x4000)?;
            self.pramin_zero(pde, 0x4000);
            self.flush_bus();
            return Ok(Some((pde, pde)));
        }
        let pde3 = take(self, 0x1000)?;
        let pde2 = take(self, 0x1000)?;
        let pde1 = take(self, 0x1000)?;
        let pde0 = take(self, 0x2000)?;
        self.pramin_zero(pde3, 0x1000);
        self.pramin_zero(pde2, 0x1000);
        self.pramin_zero(pde1, 0x1000);
        self.pramin_zero(pde0, 0x2000);
        // VA 0x1_0000_0000: pde3_idx=0, pde2_idx=0, pde1_idx=8.
        self.pramin_write64(pde3, ((pde2 >> 12) << 8) | 2);
        self.pramin_write64(pde2, ((pde1 >> 12) << 8) | 2);
        self.pramin_write64(pde1 + 8 * 8, ((pde0 >> 12) << 8) | 2);
        self.flush_bus();
        Ok(Some((pde3, pde0)))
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
            if !self.flush_tlb(pde3) {
                return None;
            }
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
        if !self.flush_tlb(pde3) {
            // Best-effort clear of written PTEs before reporting TLB flush failure.
            let mut cleared = 0u64;
            while cleared < total_pages {
                let va = va_base + cleared * 0x1000;
                let slot = (va >> 21) & 0xff;
                let pte_start = (va >> 12) & 0x1ff;
                let chunk = (512 - pte_start).min(total_pages - cleared);
                let pde0_entry_addr = pde0 + slot * 16 + 8;
                let existing = u64::from(self.pramin_read32(pde0_entry_addr))
                    | (u64::from(self.pramin_read32(pde0_entry_addr + 4)) << 32);
                if (existing & 0x3) == 2 {
                    let pte4k = (existing >> 8) << 12;
                    for i in 0..chunk {
                        self.pramin_write64(pte4k + (pte_start + i) * 8, 0);
                    }
                }
                cleared += chunk;
            }
            return None;
        }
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
        if !self.flush_tlb(pde3) {
            // Best-effort clear of written PTEs before reporting TLB flush failure.
            let mut cleared = 0u64;
            while cleared < total_pages {
                let va = va_base + cleared * 0x1000;
                let slot = (va >> 21) & 0xff;
                let pte_start = (va >> 12) & 0x1ff;
                let chunk = (512 - pte_start).min(total_pages - cleared);
                let pde0_entry_addr = pde0 + slot * 16 + 8;
                let existing = u64::from(self.pramin_read32(pde0_entry_addr))
                    | (u64::from(self.pramin_read32(pde0_entry_addr + 4)) << 32);
                if (existing & 0x3) == 2 {
                    let pte4k = (existing >> 8) << 12;
                    for i in 0..chunk {
                        self.pramin_write64(pte4k + (pte_start + i) * 8, 0);
                    }
                }
                cleared += chunk;
            }
            return None;
        }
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
            let saved_cursor = self.vram_cursor;
            let pde3 = self.alloc_vram(0x1000, 0x1000)?;
            if self.pramin_zero_checked(pde3, 0x1000).is_err() || self.flush_bus_checked().is_err()
            {
                self.vram_cursor = saved_cursor;
                return None;
            }
            self.rm_default_pdb = pde3;
        }
        Some(self.rm_default_pdb)
    }

    /// Walks (allocating intermediate tables in VRAM as needed) the 5-level GV100 MMU v2
    /// page table from `pde3` to the 4 KiB PTE table covering `va`, propagating PCI/PRAMIN errors.
    #[inline(never)]
    fn walk_or_alloc_v2_pte4k_checked(&mut self, pde3: u64, va: u64) -> Result<u64, NvStatus> {
        let mut read_or_alloc = |entry_addr: u64, bytes: u64| -> Result<u64, NvStatus> {
            let existing = self.pramin_read64_checked(entry_addr)?;
            if existing == u64::MAX {
                return Err(status::INVALID_STATE);
            }
            if (existing & 0x3) == 2 {
                Ok((existing >> 8) << 12)
            } else {
                let saved_cursor = self.vram_cursor;
                let page = self.alloc_vram(bytes, 0x1000).ok_or(status::NO_MEMORY)?;
                if let Err(st) = self.pramin_zero_checked(page, bytes) {
                    self.vram_cursor = saved_cursor;
                    return Err(st);
                }
                // Once the parent PDE write may have stored, retain the child page unless
                // retirement is confirmed (do not roll back `vram_cursor`).
                if let Err((st, may_have_stored)) =
                    self.pramin_write64_checked(entry_addr, ((page >> 12) << 8) | 2)
                {
                    if !may_have_stored {
                        self.vram_cursor = saved_cursor;
                    }
                    return Err(st);
                }
                Ok(page)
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

    #[inline(never)]
    fn rollback_default_map_prefix(
        &mut self,
        va_base: u64,
        written_pages: u64,
        restore_sparse: bool,
    ) {
        if written_pages == 0 {
            return;
        }
        self.last_map_touched_ptes = true;
        if self.unmap_rm_default_vram_checked(va_base, written_pages * 0x1000, restore_sparse)
            != status::OK
        {
            self.last_map_unconfirmed = true;
        }
    }

    /// Maps `page_count` 4 KiB sysmem pages of `os_token` at `va_base` in the RM-managed
    /// default VA space with explicit MMU v2 `read_only` and `volatile` PTE attributes and
    /// invalidates the MMU TLB. Rolls back any partially written PTE prefix on failure
    /// (restoring `SPARSE_PTE` when `restore_sparse` is true) and sets `last_map_unconfirmed`
    /// if rollback invalidation cannot be confirmed.
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    pub fn map_rm_default_sysmem_with_flags(
        &mut self,
        va_base: u64,
        os_token: u64,
        start_page: u64,
        page_count: u64,
        read_only: bool,
        volatile: bool,
        restore_sparse: bool,
    ) -> Result<(), NvStatus> {
        self.last_map_unconfirmed = false;
        self.last_map_touched_ptes = false;
        let pde3 = self.ensure_rm_default_pdb().ok_or(status::NO_MEMORY)?;
        if page_count == 0 {
            return Ok(());
        }
        // `va_base` comes from the caller's dmaOffset: refuse a range that wraps the
        // address space before any PTE is written, instead of an overflow trap.
        let span = page_count.checked_mul(0x1000).ok_or(status::NO_MEMORY)?;
        va_base.checked_add(span - 1).ok_or(status::NO_MEMORY)?;
        let mut idx = 0u64;
        let mut written = 0u64;
        while idx < page_count {
            let va = va_base + idx * 0x1000;
            let pte4k = match self.walk_or_alloc_v2_pte4k_checked(pde3, va) {
                Ok(p) => p,
                Err(st) => {
                    self.rollback_default_map_prefix(va_base, written, restore_sparse);
                    return Err(st);
                }
            };
            let pte_start = (va >> 12) & 0x1ff;
            let chunk = (512 - pte_start).min(page_count - idx);
            for i in 0..chunk {
                let mut phys = 0u64;
                if unsafe {
                    nv_rs_rmapi_os_page_dma(self.gpu_id, os_token, start_page + idx + i, &mut phys)
                } != 0
                {
                    self.rollback_default_map_prefix(va_base, written, restore_sparse);
                    return Err(status::NO_MEMORY);
                }
                let pte = default_space_sysmem_pte(phys, read_only, volatile);
                if let Err((st, may_have_stored)) =
                    self.pramin_write64_checked(pte4k + (pte_start + i) * 8, pte)
                {
                    // Only include the current page in rollback if either 32-bit half may have
                    // been stored; a failure before any store preserves an existing exact remap.
                    let rollback_pages = written + u64::from(may_have_stored);
                    self.rollback_default_map_prefix(va_base, rollback_pages, restore_sparse);
                    return Err(st);
                }
                written += 1;
            }
            idx += chunk;
        }
        if let Err(st) = self.flush_bus_checked() {
            self.rollback_default_map_prefix(va_base, written, restore_sparse);
            return Err(st);
        }
        if let Err(st) = self.flush_tlb_checked(pde3) {
            self.rollback_default_map_prefix(va_base, written, restore_sparse);
            return Err(st);
        }
        Ok(())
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
        self.map_rm_default_sysmem_with_flags(
            va_base, os_token, start_page, page_count, false, true, false,
        )
        .ok()
    }

    /// Read-only walk of the 5-level GV100 MMU v2 page table from `pde3` to the 4 KiB PTE table
    /// covering `va`, returning `Ok(None)` if any intermediate table is absent and propagating
    /// PCI/PRAMIN read errors.
    #[inline(never)]
    fn walk_v2_pte4k_checked(&mut self, pde3: u64, va: u64) -> Result<Option<u64>, NvStatus> {
        let read_next = |entry_addr: u64| -> Result<Option<u64>, NvStatus> {
            let existing = self.pramin_read64_checked(entry_addr)?;
            if existing == u64::MAX {
                return Err(status::INVALID_STATE);
            }
            if (existing & 0x3) == 2 {
                Ok(Some((existing >> 8) << 12))
            } else {
                Ok(None)
            }
        };
        let i3 = (va >> 47) & 0x3;
        let Some(pde2) = read_next(pde3 + i3 * 8)? else {
            return Ok(None);
        };
        let i2 = (va >> 38) & 0x1ff;
        let Some(pde1) = read_next(pde2 + i2 * 8)? else {
            return Ok(None);
        };
        let i1 = (va >> 29) & 0x1ff;
        let Some(pde0) = read_next(pde1 + i1 * 8)? else {
            return Ok(None);
        };
        let i0 = (va >> 21) & 0xff;
        read_next(pde0 + i0 * 16 + 8)
    }

    /// Clears 4 KiB PTEs covering `[va_base, va_base + size)` in the RM-managed default VA space
    /// (or restores `SPARSE_PTE` when `restore_sparse` is true) and invalidates the MMU TLB,
    /// returning `status::OK` only when every page-table walk/write, bus flush, and TLB
    /// invalidation completes without error.
    #[inline(never)]
    pub fn unmap_rm_default_vram_checked(
        &mut self,
        va_base: u64,
        size: u64,
        restore_sparse: bool,
    ) -> NvStatus {
        if size == 0 {
            return status::OK;
        }
        if !self.active || self.pci.is_null() {
            return status::INVALID_STATE;
        }
        if self.rm_default_pdb == 0 {
            return status::OK;
        }
        let pde3 = self.rm_default_pdb;
        let fill_pte = if restore_sparse {
            nv_rs_core::mmu::bar2_setup::SPARSE_PTE
        } else {
            0
        };
        let page_count = size.div_ceil(0x1000);
        let Some(span) = page_count.checked_mul(0x1000) else {
            return status::INVALID_ARGUMENT;
        };
        if va_base.checked_add(span - 1).is_none() {
            return status::INVALID_ARGUMENT;
        }
        let mut idx = 0u64;
        while idx < page_count {
            let va = va_base + idx * 0x1000;
            let pte_start = (va >> 12) & 0x1ff;
            let chunk = (512 - pte_start).min(page_count - idx);
            let pte4k = match self.walk_v2_pte4k_checked(pde3, va) {
                Ok(p) => p,
                Err(st) => {
                    let _ = self.flush_bus_checked();
                    let _ = self.flush_tlb_checked(pde3);
                    return st;
                }
            };
            if let Some(pte4k) = pte4k {
                for i in 0..chunk {
                    if let Err((st, _)) =
                        self.pramin_write64_checked(pte4k + (pte_start + i) * 8, fill_pte)
                    {
                        let _ = self.flush_bus_checked();
                        let _ = self.flush_tlb_checked(pde3);
                        return st;
                    }
                }
            }
            idx += chunk;
        }
        if let Err(st) = self.flush_bus_checked() {
            return st;
        }
        match self.flush_tlb_checked(pde3) {
            Ok(()) => status::OK,
            Err(st) => st,
        }
    }

    /// Clears 4 KiB PTEs covering `[va_base, va_base + size)` in the RM-managed default VA space
    /// and invalidates the MMU TLB (used to roll back partial scatter DMA mappings on error).
    #[inline(never)]
    pub fn unmap_rm_default_vram(&mut self, va_base: u64, size: u64) {
        let _ = self.unmap_rm_default_vram_checked(va_base, size, false);
    }

    /// Maps a contiguous VRAM range `[vram_phys, vram_phys + size)` at `va_base` in the
    /// RM-managed default VA space with explicit MMU v2 `pte_kind`, `read_only`, and `volatile`
    /// attributes and invalidates the MMU TLB. Rolls back any partially written PTEs on error
    /// (restoring `SPARSE_PTE` when `restore_sparse` is true) and sets `last_map_unconfirmed`
    /// if rollback cannot be confirmed.
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    pub fn map_rm_default_vram_with_flags(
        &mut self,
        va_base: u64,
        vram_phys: u64,
        size: u64,
        pte_kind: u8,
        read_only: bool,
        volatile: bool,
        restore_sparse: bool,
    ) -> Result<(), NvStatus> {
        self.last_map_unconfirmed = false;
        self.last_map_touched_ptes = false;
        let pde3 = self.ensure_rm_default_pdb().ok_or(status::NO_MEMORY)?;
        let page_count = size.div_ceil(0x1000);
        if page_count == 0 {
            return Ok(());
        }
        // `va_base` comes from the caller's dmaOffset: refuse a range that wraps the
        // address space before any PTE is written, instead of an overflow trap.
        let span = page_count.checked_mul(0x1000).ok_or(status::NO_MEMORY)?;
        va_base.checked_add(span - 1).ok_or(status::NO_MEMORY)?;
        vram_phys.checked_add(span - 1).ok_or(status::NO_MEMORY)?;
        let mut idx = 0u64;
        let mut written = 0u64;
        while idx < page_count {
            let va = va_base + idx * 0x1000;
            let pte4k = match self.walk_or_alloc_v2_pte4k_checked(pde3, va) {
                Ok(p) => p,
                Err(st) => {
                    self.rollback_default_map_prefix(va_base, written, restore_sparse);
                    return Err(st);
                }
            };
            let pte_start = (va >> 12) & 0x1ff;
            let chunk = (512 - pte_start).min(page_count - idx);
            for i in 0..chunk {
                let phys = vram_phys + (idx + i) * 0x1000;
                let pte = default_space_vram_pte(phys, pte_kind, read_only, volatile);
                if let Err((st, may_have_stored)) =
                    self.pramin_write64_checked(pte4k + (pte_start + i) * 8, pte)
                {
                    let rollback_pages = written + u64::from(may_have_stored);
                    self.rollback_default_map_prefix(va_base, rollback_pages, restore_sparse);
                    return Err(st);
                }
                written += 1;
            }
            idx += chunk;
        }
        if let Err(st) = self.flush_bus_checked() {
            self.rollback_default_map_prefix(va_base, written, restore_sparse);
            return Err(st);
        }
        if let Err(st) = self.flush_tlb_checked(pde3) {
            self.rollback_default_map_prefix(va_base, written, restore_sparse);
            return Err(st);
        }
        Ok(())
    }

    /// Maps a contiguous VRAM range `[vram_phys, vram_phys + size)` at `va_base` in the
    /// RM-managed default VA space and invalidates the MMU TLB. Rolls back any partially written
    /// PTEs if intermediate page-table allocation fails midway.
    #[inline(never)]
    pub fn map_rm_default_vram(
        &mut self,
        va_base: u64,
        vram_phys: u64,
        size: u64,
        pte_kind: u8,
    ) -> Option<()> {
        self.map_rm_default_vram_with_flags(
            va_base, vram_phys, size, pte_kind, false, false, false,
        )
        .ok()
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
    ) -> Result<Option<u64>, NvStatus> {
        if !self.active || self.pci.is_null() || pde3 == 0 || !gpfifo_entries.is_power_of_two() {
            return Ok(None);
        }
        // A full arena is an error; the first page goes back (nothing has seen it) unless
        // another allocator moved the cursor in between (`arena_rollback`).
        let saved = self.vram_cursor;
        let Some(inst) = self.alloc_vram(0x1000, 0x1000) else {
            return Err(status::NO_MEMORY);
        };
        let Some(mb) = self.alloc_vram(0x1000, 0x1000) else {
            self.arena_rollback(saved, inst);
            return Err(status::NO_MEMORY);
        };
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

        let Ok(bind_word) = nv_rs_core::fifo::ccsr_binding(inst, Aperture::Video) else {
            return Ok(None);
        };
        let gpu_id = self.gpu_id;
        let _ = self.bind(gpu_id, hw_chid, bind_word);
        let _ = self.enable(gpu_id, hw_chid);
        // hwtest 8 order check against the stock RM trace (`bind` -> `enable_set` -> TLB
        // invalidate -> runlist submit): this path bound and enabled but never invalidated the
        // TLB, so PFIFO could parse the runlist against stale TLB entries for the new PDB
        // (found on GM107; other architectures keep their existing order).
        if self.arch_mode.is_maxwell() {
            let _ = self.flush_tlb(pde3);
        }
        Ok(Some(inst))
    }

    /// Whether `pages` 4 KiB pages still fit in the internal arena (`alloc_vram`), so that a
    /// caller can refuse a multi-step setup before its first write instead of halfway.
    pub fn arena_has_room(&self, pages: u64) -> bool {
        pages
            .checked_mul(0x1000)
            .and_then(|bytes| self.vram_cursor.checked_sub(bytes))
            .is_some_and(|lowest| (lowest & !0xfff) >= self.vram_floor)
    }

    /// Submits a GV100 CE runlist containing all active UVM channels on `runlist`,
    /// and caches them so subsequent RM user runlist rebuilds preserve them.
    #[inline(never)]
    pub fn uvm_submit_ce_runlist(
        &mut self,
        runlist: u32,
        entries: &[(u16, u16, u64, u64)],
    ) -> NvStatus {
        if !self.active || self.pci.is_null() {
            return status::INVALID_STATE;
        }
        if (runlist as usize) >= MAX_RUNLISTS {
            return status::INVALID_ARGUMENT;
        }
        let rl = runlist as usize;
        let mut next = KernelVec::new();
        for &src in entries.iter() {
            if next.push(src).is_none() {
                next.clear_and_free();
                return status::NO_MEMORY;
            }
        }
        let mut prev = core::mem::replace(&mut self.uvm_rl_entries[rl], next);
        let gpu_id = self.gpu_id;
        let st = self.runlist_begin(gpu_id, runlist);
        if st != status::OK {
            let mut failed = core::mem::replace(&mut self.uvm_rl_entries[rl], prev);
            failed.clear_and_free();
            return st;
        }
        let st = self.runlist_submit(gpu_id, runlist);
        if st != status::OK {
            let mut failed = core::mem::replace(&mut self.uvm_rl_entries[rl], prev);
            failed.clear_and_free();
            return st;
        }
        prev.clear_and_free();
        status::OK
    }

    /// Phase 1 of `_nv028267rm` UVM CE channel teardown: disable channel, preempt TSG, bus flush.
    #[inline(never)]
    pub fn uvm_disable_preempt_ce_channel(&mut self, hw_tsg_id: u32, hw_chid: u32) -> NvStatus {
        if !self.active || self.pci.is_null() {
            return status::INVALID_STATE;
        }
        let gpu_id = self.gpu_id;
        let st = self.disable(gpu_id, hw_chid);
        if st != status::OK {
            return st;
        }
        let st = self.preempt_group(gpu_id, hw_tsg_id, true, None);
        self.flush_bus();
        st
    }

    /// Phase 2 of `_nv028267rm` UVM CE channel teardown (after runlist removal): flush runlist,
    /// snapshot channel status, unbind CCSR, and flush bus.
    #[inline(never)]
    pub fn uvm_finish_unbind_ce_channel(&mut self, hw_chid: u32) -> NvStatus {
        if !self.active || self.pci.is_null() {
            return status::INVALID_STATE;
        }
        let gpu_id = self.gpu_id;
        self.runlist_flush(gpu_id);
        let ch_st = self.channel_status(gpu_id, hw_chid);
        if ch_st == u32::MAX {
            return status::RESOURCE_LOST;
        }
        let st = self.unbind(gpu_id, hw_chid);
        self.flush_bus();
        st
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
        let _ = self.flush_tlb(old_pde3);
        if vidmem {
            let _ = self.flush_tlb(new_pde3);
        }
    }

    /// Maps the 3 global GR circular buffers (`BUNDLE_CB`, `PAGEPOOL`, `ATTRIBUTE_CB`)
    /// referenced by the saved golden context image into a stock-UVM-owned VRAM V2 page
    /// directory (`pde3`), walking existing PDEs via PRAMIN without clobbering any
    /// UVM-created entries, then flushes the bus and invalidates the GV100 MMU TLB.
    ///
    /// When a directory or table is missing and the arena cannot hold the worst case of new
    /// tables (`nv_rs_core::uvm::mmu_v2::table_pages_worst_case`), nothing is written and the
    /// call fails with `NO_MEMORY`. That room check is advisory: on the stock-UVM interface
    /// path another allocator can take arena pages after it (different mutex). A table
    /// allocation that still fails stops the call halfway: the entries written so far stay,
    /// each pointing at a zeroed table (no dangling entry), they are made visible (flush and
    /// TLB invalidate), and `NO_MEMORY` is returned. So the call is not all-or-nothing.
    #[inline(never)]
    pub fn uvm_map_global_ctx_in_pde3(&mut self, pde3: u64) -> Result<(), NvStatus> {
        use nv_rs_core::uvm::mmu_v2;
        use nv_rs_core::uvm::va_space::Protection;

        if !self.active || self.pci.is_null() || pde3 == 0 {
            return Ok(());
        }
        let globals = self.global_ctx_buffers_phys();
        if self.global_ctx_needs_tables(pde3, &globals) {
            let mut worst = 0u64;
            for &(va_base, phys_base, size) in &globals {
                if va_base != 0 && phys_base != 0 {
                    worst = worst.saturating_add(mmu_v2::table_pages_worst_case(size));
                }
            }
            if !self.arena_has_room(worst) {
                return Err(status::NO_MEMORY);
            }
        }
        // The check above is advisory: on the stock-UVM interface path (`nv_rs_rm_api_lock`
        // only) an RM ioctl (`nv_rs_rmapi_lock`) can take arena pages after it, so
        // `alloc_vram` can still fail here. Then the entries written so far are made visible
        // (flush and TLB invalidate) before the error is returned.
        let fail = |engine: &mut Self| -> Result<(), NvStatus> {
            engine.flush_bus();
            let _ = engine.flush_tlb(pde3);
            Err(status::NO_MEMORY)
        };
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
                        return fail(self);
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
                        return fail(self);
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
                        return fail(self);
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
                        return fail(self);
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
        let _ = self.flush_tlb(pde3);
        Ok(())
    }

    /// Whether mapping `globals` below `pde3` needs any new directory or table: a read-only
    /// walk of the existing entries (the same reads `uvm_map_global_ctx_in_pde3` does).
    fn global_ctx_needs_tables(&self, pde3: u64, globals: &[(u64, u64, u64); 5]) -> bool {
        use nv_rs_core::uvm::mmu_v2;
        let entry = |engine: &Self, addr: u64| {
            u64::from(engine.pramin_read32(addr))
                | (u64::from(engine.pramin_read32(addr + 4)) << 32)
        };
        let next = |e: u64| ((e >> 8) & 0x01ff_ffff) << 12;
        for &(va_base, phys_base, size) in globals {
            if va_base == 0 || phys_base == 0 || size == 0 {
                continue;
            }
            for p in 0..size / mmu_v2::PAGE_4K {
                let (i3, i2, i1, i0, _) = mmu_v2::va_indices_4k(va_base + p * mmu_v2::PAGE_4K);
                let e3 = entry(self, pde3 + u64::from(i3) * 8);
                if e3 & 0x6 == 0 {
                    return true;
                }
                let e2 = entry(self, next(e3) + u64::from(i2) * 8);
                if e2 & 0x6 == 0 {
                    return true;
                }
                let e1 = entry(self, next(e2) + u64::from(i1) * 8);
                if e1 & 0x6 == 0 {
                    return true;
                }
                let e0 = entry(self, next(e1) + u64::from(i0) * 16 + 8);
                if e0 & 0x6 == 0 {
                    return true;
                }
            }
        }
        false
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
            let v = self.rd32(MMU_INVALIDATE_REG);
            if v == u32::MAX || v & 0x8000_0000 == 0 {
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

    fn flush_bus_checked(&self) -> Result<(), NvStatus> {
        self.pci_write32_checked(BUS_FLUSH_REG, 1)?;
        for _ in 0..10_000 {
            let v = self.pci_read32_checked(BUS_FLUSH_REG)?;
            if v == u32::MAX {
                return Err(status::INVALID_STATE);
            }
            if v & 1 == 0 {
                return Ok(());
            }
        }
        Err(status::TIMEOUT)
    }

    fn flush_bus(&self) {
        let _ = self.flush_bus_checked();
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
            if i0 == u32::MAX {
                return;
            }
            if i0 != 0 {
                self.wr32(0x4_0108 + p * 0x2000, i0);
            }
            let i1 = self.rd32(0x4_0148 + p * 0x2000);
            if i1 == u32::MAX {
                return;
            }
            if i1 != 0 {
                self.wr32(0x4_0148 + p * 0x2000, i1);
            }
        }
        let intr = self.rd32(0x2100);
        if intr == u32::MAX {
            return;
        }
        if intr != 0 {
            self.wr32(0x2100, intr);
        }
        // `0x100e60` is the GV100 HUB MMU fault status; it does not exist on GM10x, where
        // touching it raises a PRI timeout (ringmaster 0x120058 bit 8, error 0xbadf1100 at
        // 0x122120) that is never acknowledged (claude hwtest 27b).
        let fstat = if self.arch_mode.is_maxwell() { 0 } else { self.rd32(0x10_0e60) };
        if fstat != 0 && fstat != u32::MAX {
            self.wr32(0x10_0e60, 0x8000_0000);
        }
        let fid = self.rd32(0x259c);
        if fid != 0 && fid != u32::MAX {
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
        bar1_bytes: u64,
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
        self.bar1_identity_bytes = bar1_bytes;
        let (vram_cursor, vram_floor, _) = gv100_vram_window(vram_usable);
        self.vram_cursor = vram_cursor;
        self.vram_floor = vram_floor;
        self.vram_end = vram_floor.saturating_add(512 * 1024 * 1024);
        self.arena_pages.close();
        self.disarm_pgraph_irq();
        self.used_runlists = 0;
        self.golden_shadow.clear_and_free();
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
            self.runlist_pending[rl] = [false; 2];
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
        self.bar1_ext_bytes = 0;
        self.flush_bus();
        // Invalidate BAR1 MMU TLB (VID_MEM PDB aperture = 0, INVALIDATE_ENTRIES = 0x8000_00c5).
        let mut ready = false;
        for _ in 0..10_000 {
            let v = self.rd32(0x10_0c80);
            if v == u32::MAX {
                return;
            }
            if v & 0x00ff_0000 != 0 {
                ready = true;
                break;
            }
        }
        if !ready {
            return;
        }
        self.wr32(MMU_INVALIDATE_PDB_REG, ((pde3 >> 12) as u32) << 4);
        self.wr32(MMU_INVALIDATE_UPPER_REG, ((pde3 >> 40) & 0xf_ffff) as u32);
        self.wr32(MMU_INVALIDATE_REG, 0x8000_00c5);
        let mut acked = false;
        for _ in 0..10_000 {
            let v = self.rd32(0x10_0c80);
            if v == u32::MAX {
                return;
            }
            if v & 0x8000 != 0 {
                acked = true;
                break;
            }
        }
        if !acked {
            return;
        }
        self.flush_bus();
        // Publish extended BAR1 extent only after invalidation completes so peer P2P
        // never observes an uninvalidated translation.
        self.bar1_ext_bytes = if max_dir > 4 {
            (u64::from(max_dir) << 29).min(end_va) - self.bar1_identity_base
        } else {
            0
        };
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
        let Ok(Some((pde3, pde0))) = self.uvm_create_vas() else {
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
        if !self.flush_tlb(pde3) {
            unsafe { nv_rs_bringup_note(self.pci, NOTE_SCRUB_CE, 8) };
            return;
        }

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
                let v = self.rd32(TSG_PREEMPT_REG);
                if v == u32::MAX {
                    break;
                }
                if (v & (1 << 20)) == 0 {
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
                let v = self.rd32(eng_rl_reg);
                if v == u32::MAX {
                    break;
                }
                if (v & (1 << 20)) == 0 {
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
                let v = self.rd32(eng_rl_reg);
                if v == u32::MAX {
                    break;
                }
                if (v & (1 << 20)) == 0 {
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
        crate::rmapi_node::signal_hbm_instability(
            self.gpu_id,
            nv_rs_core::gpu::hbm_clock::HbmBackoffReason::CeTimeout,
        );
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

    pub(crate) fn has_gp107_graphics(&self) -> bool {
        self.gp107_graphics.is_some()
    }

    /// GP100 runtime teardown only: pulse PFIFO, PGRAPH and the copy engines through
    /// `NV_PMC_ENABLE` (as the gk104 FIFO recovery resets a stuck engine) so a channel a killed
    /// client left hung cannot keep the teardown from reaching the ACR restore, which holds GR and
    /// FIFO in reset anyway. `reason`: 1 drain timed out, 2 unbind failed, 4 GR not idle. Note
    /// 0x4c470343 = reason | 0x100 when `NV_PMC_ENABLE` read back with every bit set again.
    #[inline(never)]
    fn reset_gp100_channel_hardware(&mut self, reason: u32) -> bool {
        const PMC_ENABLE: u32 = 0x200;
        const PMC_ENABLE_PFIFO: u32 = 1 << 8;
        const PMC_ENABLE_PGRAPH: u32 = 1 << 12;
        const PMC_ENABLE_ALL_CE: u32 = (1 << 6)
            | (1 << 7)
            | (1 << 9)
            | (1 << 10)
            | (1 << 11)
            | (1 << 21)
            | (1 << 22)
            | (1 << 23)
            | (1 << 24);
        let mask = PMC_ENABLE_PFIFO | PMC_ENABLE_PGRAPH | PMC_ENABLE_ALL_CE;
        let restored = (|| {
            let pmc = self.read_pascal_register(PMC_ENABLE)?;
            self.write_pascal_register(u64::from(PMC_ENABLE), pmc & !mask).ok()?;
            let _ = self.read_pascal_register(PMC_ENABLE)?;
            unsafe { nv_rs_os_busy_us(20) };
            self.write_pascal_register(u64::from(PMC_ENABLE), pmc | mask).ok()?;
            let after = self.read_pascal_register(PMC_ENABLE)?;
            unsafe { nv_rs_os_busy_us(20) };
            (after & (pmc | PMC_ENABLE_PFIFO) == (pmc | PMC_ENABLE_PFIFO)).then_some(())
        })()
        .is_some();
        if restored {
            self.clear_pfifo_pbdma_intrs();
        }
        unsafe { nv_rs_bringup_note(self.pci, 0x4c47_0343, reason | (u32::from(restored) << 8)) };
        restored
    }

    /// GP100 PCIe copy engines that may be handed out (`kernel_ce::GP100_PCIE_PRESENT` at most),
    /// from the live PCE crossbar; a failed BAR0 read counts as unreadable.
    #[inline(never)]
    fn gp100_copy_present(&self) -> u32 {
        use nv_rs_core::rmapi::providers::kernel_ce::{self, CeMapping};
        let mut words = [u32::MAX; kernel_ce::REGISTERS.len()];
        for (word, register) in words.iter_mut().zip(kernel_ce::REGISTERS) {
            let mut value = 0;
            if !self.pci.is_null()
                && unsafe { nv_rs_pci_read32(self.pci, u64::from(register), &mut value) } == 0
            {
                *word = value;
            }
        }
        CeMapping::gp100_pcie_present(&words)
    }

    fn copy_gr_context(
        &mut self,
        address: u64,
        image_bytes: u64,
        mapping_bytes: u64,
        runlists: &dyn RunlistOwner,
        compute_preemption: Option<ComputePreemptMode>,
    ) -> bool {
        if let Some(mode) = compute_preemption {
            if self.copy_gp107_pramin(address, self.gr_ctx_vram, image_bytes).is_err() {
                return false;
            }
            for &(offset, value) in &crate::gp107_firmware::CLONED_CONTEXT_HEADER {
                if !write_pramin_word_verified(
                    address + offset as u64,
                    value,
                    |reg| self.read_pci_checked(reg),
                    |reg, word| self.write_pascal_register(reg, word).is_ok(),
                    || self.flush_pascal_bar1().is_ok(),
                ) {
                    return false;
                }
            }
            if self.pramin_zero_pascal_checked(address + image_bytes, mapping_bytes - image_bytes).is_err() {
                return false;
            }
            if self.gp100_cilp_on() {
                self.zero_gp100_save_counters(address);
            }
            return self.gp107_program_main_compute_preemption(address, mode);
        }
        // GM10x copies the golden image over PRAMIN (`golden_ctx_copy`); others try the scrub CE.
        match self.golden_ctx_copy(address, image_bytes, runlists) {
            ScrubCeOutcome::Done => true,
            ScrubCeOutcome::Unavailable => {
                self.pramin_copy(address, self.gr_ctx_vram, image_bytes);
                self.flush_bus();
                true
            }
            ScrubCeOutcome::RetirePending => false,
        }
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
        let mapping_size = if self.has_gp107_graphics() {
            main_sz.next_multiple_of(0x1000)
        } else {
            main_sz
        };
        for slot in self.tsg_gr_ctxs.iter() {
            if slot.active && slot.group_id == group_id {
                return Ok((slot.vram, mapping_size));
            }
        }
        let compute_preemption = if self.has_gp107_graphics() {
            Some(
                runlists
                    .gp107_compute_preemption(self.gpu_id, group_id)
                    .ok_or(status::INVALID_STATE)?,
            )
        } else {
            None
        };
        // Resolve any already-pending CE retirement BEFORE selecting an inactive cached slot
        // or allocating fresh VRAM from the monotonic internal arena.
        if self.scrub_ce.retire_pending && !self.stop_scrub_ce(runlists) {
            return Err(NvStatus(0x65));
        }
        // A slot kept by an unproven teardown is never taken (`kept`); with no free slot a
        // new one is added below, which fails cleanly when it cannot grow.
        if let Some(pos) =
            nv_rs_core::mmu::arena_pages::gr_ctx_slot_to_take(self.tsg_gr_ctxs.as_slice())
        {
            let vram = if self.tsg_gr_ctxs.as_slice()[pos].vram != 0 {
                self.tsg_gr_ctxs.as_slice()[pos].vram
            } else {
                match self.alloc_vram(mapping_size, 0x1000) {
                    Some(v) => v,
                    None => return Err(status::NO_MEMORY),
                }
            };
            if !self.copy_gr_context(vram, main_sz, mapping_size, runlists, compute_preemption) {
                // PRAMIN copies are synchronous. Keep the slot inactive for
                // a complete rewrite, unless an asynchronous CE may own it.
                self.tsg_gr_ctxs.as_mut_slice()[pos].vram =
                    if compute_preemption.is_some() { vram } else { 0 };
                return Err(NvStatus(0x65));
            }
            self.tsg_gr_ctxs.as_mut_slice()[pos] = TsgGrCtx {
                active: true,
                group_id,
                vram,
                kept: false,
            };
            self.gm107_chan_ctx_header_fixup(vram);
            return Ok((vram, mapping_size));
        }
        if self.has_gp107_graphics() && !self.tsg_gr_ctxs.reserve_one() {
            return Err(status::NO_MEMORY);
        }
        let vram = match self.alloc_vram(mapping_size, 0x1000) {
            Some(v) => v,
            None => return Err(status::NO_MEMORY),
        };
        if !self.copy_gr_context(vram, main_sz, mapping_size, runlists, compute_preemption) {
            if compute_preemption.is_some() {
                let _ = self.tsg_gr_ctxs.push(TsgGrCtx {
                    active: false,
                    group_id: 0,
                    vram,
                    kept: false,
                });
            }
            return Err(NvStatus(0x65));
        }
        let _ = self.tsg_gr_ctxs.push(TsgGrCtx {
            active: true,
            group_id,
            vram,
            kept: false,
        });
        self.gm107_chan_ctx_header_fixup(vram);
        Ok((vram, mapping_size))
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
        if let Some(resources) = self.gp107_graphics.as_ref() {
            let [a, b, c] = resources.global_mappings();
            return [a, b, c, (0, 0, 0), (0, 0, 0)];
        }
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

    fn wait_teardown_mask_clear(&self, reg: u64, mask: u32) -> bool {
        for _ in 0..50_000 {
            let Some(value) = self.read_pascal_register(reg as u32) else {
                return false;
            };
            if value & mask == 0 {
                return true;
            }
            unsafe { nv_rs_os_busy_us(1) };
        }
        false
    }

    #[inline(never)]
    pub fn deactivate(&mut self) -> Result<(), i32> {
        let verified = self.has_gp107_graphics();
        if verified && (!self.active || self.pci.is_null()) {
            return Err(-16);
        }
        self.note_arena_end();
        let mut drained = true;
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
                drained &= self.write_pascal_register(reg, cur | 0x800).is_ok()
                    && cur != u32::MAX;
            }
            // 2. Preempt all TSGs ever scheduled (`_nv040364rm` + `_nv028338rm`:
            //    write `0x2634 = 0x0100_0000 | tsg`, poll `0x2634 & (1 << 20) == 0`).
            for &entry in self.tracked_tsgs.as_slice() {
                if !self.arch_mode.is_pascal() && matches!(entry.runlist, 1..=5) {
                    continue;
                }
                // Never overlap preempts (`preempt_issue_guarded`): a pending one gets the
                // same wait first; still pending, this TSG is not written and not drained.
                let pending = self
                    .read_pascal_register(TSG_PREEMPT_REG as u32)
                    .is_some_and(|v| v != u32::MAX && (v & (1 << 20)) != 0);
                if pending && !self.wait_teardown_mask_clear(TSG_PREEMPT_REG, 1 << 20) {
                    drained = false;
                    continue;
                }
                drained &= self.write_pascal_register(
                    TSG_PREEMPT_REG,
                    0x0100_0000 | (entry.tsg_id & 0xfff),
                ).is_ok();
                drained &= self.wait_teardown_mask_clear(TSG_PREEMPT_REG, 1 << 20);
            }
            // 3. Stop & drain all used runlists (`_nv028277rm` + `_nv028181rm` + `_nv028101rm`):
            //    disable scheduling (`0x2630`), submit empty runlists (`entries = 0`),
            //    runlist preempt (`0x2638 = mask`, poll `0x2638 & mask == 0`), re-enable `0x2630`.
            if self.used_runlists != 0 {
                if let Some(sched) = self.read_pci_checked(SCHED_DISABLE_REG).filter(|&value| value != u32::MAX && (!verified || value >> 20 != 0xbad)) {
                    drained &= self.write_pascal_register(
                        SCHED_DISABLE_REG,
                        sched | self.used_runlists,
                    ).is_ok();
                    for rl in 0..MAX_RUNLISTS {
                        if (self.used_runlists >> rl) & 1 != 0 {
                            let idx = usize::from(self.runlist_flip[rl]);
                            let buf = self.runlist_bufs[rl][idx];
                            self.flush_bus();
                            drained &= self.write_pascal_register(
                                RUNLIST_BASE_REG, (buf >> 12) as u32,
                            ).is_ok();
                            drained &= self.write_pascal_register(
                                RUNLIST_SUBMIT_REG, (rl as u32) << 20,
                            ).is_ok();
                            if verified {
                                drained &= self.wait_teardown_mask_clear(
                                    0x2284 + 8 * rl as u64, 1 << 20,
                                );
                            }
                            self.runlist_flip[rl] ^= 1;
                        }
                    }
                    drained &= self.write_pascal_register(
                        RUNLIST_PREEMPT_REG, self.used_runlists,
                    ).is_ok();
                    drained &= self.wait_teardown_mask_clear(
                        RUNLIST_PREEMPT_REG, self.used_runlists,
                    );
                    if let Some(sched) = self.read_pci_checked(SCHED_DISABLE_REG).filter(|&value| {
                        value != u32::MAX && (!verified || drained && value >> 20 != 0xbad)
                    }) {
                        drained &= self.write_pascal_register(
                            SCHED_DISABLE_REG, sched & !self.used_runlists,
                        ).is_ok();
                    } else {
                        drained = false;
                    }
                } else {
                    drained = false;
                }
            }
            // GP100: a channel left hung by a killed client (or a PBDMA stuck on a method)
            // keeps the preempt and runlist updates pending forever. The runtime is being torn
            // down and the ACR restore holds GR/FIFO in reset next, so reset the channel
            // hardware here instead of quarantining the card.
            let gp100 = verified && self.arch_mode == EngineArchMode::Pascal(ChipId::Gp100);
            if verified && !drained {
                if !gp100 || !self.reset_gp100_channel_hardware(1) {
                    self.golden_shadow.clear_and_free();
                    self.active = false;
                    return Err(-5);
                }
            }
            // 4. Unbind all channels ever bound (`_nv027719rm`: `0x800000 + 8*ch = 0`).
            for index in 0..self.tracked_channels.as_slice().len() {
                let reg = CCSR_BASE + 8 * u64::from(self.tracked_channels.as_slice()[index]);
                let mut unbound = self.write_pascal_register(reg, 0).is_ok()
                    && (!verified || self.read_pascal_register(reg as u32) == Some(0));
                if verified && !unbound && gp100 && self.reset_gp100_channel_hardware(2) {
                    unbound = self.read_pascal_register(reg as u32) == Some(0);
                }
                if verified && !unbound {
                    self.golden_shadow.clear_and_free();
                    self.active = false;
                    return Err(-5);
                }
            }
            // If a replayable MMU fault (NV_PMC_INTR_0 bit 9 = 0x200) is pending, cancel
            // all stalled replayable faults globally (`REPLAY_CANCEL_GLOBAL` = 4 << 3) so
            // PGRAPH can drain and `gr_unload` never times out.
            let pmc0 = self.rd32(0x100);
            if pmc0 != u32::MAX && (pmc0 & 0x200) != 0 {
                for _ in 0..10_000 {
                    let v = self.rd32(0x10_0c80);
                    if v == u32::MAX || (v & 0x00ff_0000) != 0 {
                        break;
                    }
                }
                self.wr32(0x10_0cb8, 0);
                self.wr32(0x10_0cec, 0);
                // TRIGGER | ALL_VA | ALL_PDB | REPLAY_CANCEL_GLOBAL (4<<3) | SYS_MEMBAR | ACK_GLOBALLY
                self.wr32(0x10_0cbc, 0x8000_00e3);
                for _ in 0..10_000 {
                    let v = self.rd32(0x10_0c80);
                    if v == u32::MAX || (v & 0x8000) != 0 {
                        break;
                    }
                }
            }
            // If a non-replayable HUB MMU fault (`0x100e60` VALID bit 31) or a stuck TSG
            // preempt (`0x2634` PENDING bit 20) is latched, reset CE0..CE8 via `NV_PMC_ENABLE`
            // and clear PFIFO/PBDMA/MMU fault status so PMU unbind (`_nv052303rm`) and ACR
            // WPR unlock never time out and leave BAR0 leaked across module reloads.
            let fstat = if self.arch_mode.is_maxwell() { 0 } else { self.rd32(0x10_0e60) };
            let tsg_preempt = self.rd32(TSG_PREEMPT_REG);
            if (fstat != u32::MAX && (fstat & 0x8000_0000) != 0)
                || (tsg_preempt != u32::MAX && (tsg_preempt & (1 << 20)) != 0)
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
            let mut idle = nv_rs_core::gpu::gr_golden::wait_gr_idle(self);
            if verified && idle != status::OK && gp100 && self.reset_gp100_channel_hardware(4) {
                idle = nv_rs_core::gpu::gr_golden::wait_gr_idle(self);
            }
            if verified && idle != status::OK {
                self.golden_shadow.clear_and_free();
                self.active = false;
                return Err(-5);
            }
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
        if verified {
            if let Err(error) = self.restore_pascal_userd_bar1() {
                self.golden_shadow.clear_and_free();
                self.active = false;
                return Err(error);
            }
        }
        self.used_runlists = 0;
        self.clear_and_free();
        self.clear_pfifo_pbdma_intrs();
        if !verified {
            if let Err(error) = self.restore_pascal_userd_bar1() {
                unsafe { nv_rs_bringup_note(self.pci, 0x4c47_0076, error as u32) };
            }
        }
        self.gp107_graphics = None;
        self.active = false;
        self.gr_ctx_vram = 0;
        self.bundle_cb_phys = 0;
        self.pagepool_phys = 0;
        self.attrib_cb_phys = 0;
        self.patch_buf_phys = 0;
        self.priv_map_phys = 0;
        self.bar1_identity_base = 0;
        self.bar1_identity_bytes = 0;
        self.rm_default_pdb = 0;
        self.last_map_unconfirmed = false;
        self.last_map_touched_ptes = false;
        if self.pascal_userd_bar1.is_none() {
            self.gpu_id = 0;
        }
        self.pci = core::ptr::null_mut();
        Ok(())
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
    /// Invalidates the hardware MMU TLB for `pdb_phys`, propagating any PCI read/write,
    /// bus-flush, or hardware acknowledgement timeout error.
    #[inline(never)]
    pub fn flush_tlb_checked(&mut self, pdb_phys: u64) -> Result<(), NvStatus> {
        if !self.active || self.pci.is_null() || pdb_phys == 0 {
            return Err(status::INVALID_STATE);
        }
        let pdb_in_vram = pdb_phys >= self.vram_floor && pdb_phys < self.vram_end;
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
                // The two writes, then wait for `0x100c80` bit 15 to be SET: on GM107 that bit
                // reports the invalidate done (stock reads 0x208000 here; nouveau
                // `gf100_vmm_invalidate` waits for `& 0x8000`). The generic op waits for it
                // clear, which never comes; the GM107 bring-up ran with that timeout ignored,
                // so a missing ack stays non-fatal here too (only a dead GPU fails).
                for op in &ops[..2] {
                    self.exec_legacy_mmio_checked(*op)?;
                }
                for _ in 0..10_000 {
                    let v = self.pci_read32_checked(u64::from(mmu_v1::NV_PFB_PRI_MMU_CTRL))?;
                    if v == u32::MAX {
                        return Err(status::INVALID_STATE);
                    }
                    if v & mmu_v1::NV_PFB_PRI_MMU_CTRL_ATOMIC_CAPABILITY_BUSY_BIT != 0 {
                        break;
                    }
                }
                self.flush_bus_checked()?;
                return Ok(());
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
                if unsafe { nv_rs_pascal_tlb_ack() } != 0 {
                    // `pascal_tlb_ack`: the same three writes, with the waits nouveau and the
                    // BAR1 invalidate here use (space before, PRI_FIFO_EMPTY set after); the
                    // legacy poll below waits for bit 15 clear, which an idle MMU never shows.
                    self.poll_mmu_ctrl_checked(mmu_v2_pascal::invalidate_space)?;
                    for op in &ops[..3] {
                        self.exec_legacy_mmio_checked(*op)?;
                    }
                    self.poll_mmu_ctrl_checked(mmu_v2_pascal::invalidate_done)?;
                    self.flush_bus_checked()?;
                    return Ok(());
                }
                for op in ops {
                    self.exec_legacy_mmio_checked(op)?;
                }
                self.flush_bus_checked()?;
                return Ok(());
            }
            EngineArchMode::VoltaGv100 | EngineArchMode::GspRm(_) => {}
        }
        let mut ready = false;
        for _ in 0..10_000 {
            let v = self.pci_read32_checked(0x10_0c80)?;
            if v == u32::MAX {
                return Err(status::INVALID_STATE);
            }
            if v & 0x00ff_0000 != 0 {
                ready = true;
                break;
            }
        }
        if !ready {
            return Err(status::TIMEOUT);
        }
        let lo = (((pdb_phys >> 12) as u32) << 4) | 0x2;
        let hi = ((pdb_phys >> 40) & 0xf_ffff) as u32;
        self.pci_write32_checked(0x10_0cb8, lo)?;
        self.pci_write32_checked(0x10_0cec, hi)?;
        self.pci_write32_checked(0x10_0cbc, 0x8000_00c3)?;
        let mut acked = false;
        for _ in 0..10_000 {
            let v = self.pci_read32_checked(0x10_0c80)?;
            if v == u32::MAX {
                return Err(status::INVALID_STATE);
            }
            if v & 0x8000 != 0 {
                acked = true;
                break;
            }
        }
        if !acked {
            return Err(status::TIMEOUT);
        }
        // GV100 requires 2 post-invalidate membars to flush HSHUB (`uvm_volta.c:73-76`, bug 1975028).
        self.flush_bus_checked()?;
        self.flush_bus_checked()?;
        Ok(())
    }

    #[inline(never)]
    #[must_use]
    pub fn flush_tlb(&mut self, pdb_phys: u64) -> bool {
        self.flush_tlb_checked(pdb_phys).is_ok()
    }

    /// Executes one `legacy_hal::MmioOp` against this GPU's BAR0 space with checked PCI I/O.
    #[inline(never)]
    fn exec_legacy_mmio_checked(&self, op: MmioOp) -> Result<u32, NvStatus> {
        match op {
            MmioOp::Write32 { reg, val } => {
                self.pci_write32_checked(u64::from(reg), val)?;
                Ok(0)
            }
            MmioOp::Read32 { reg } => {
                let v = self.pci_read32_checked(u64::from(reg))?;
                if v == u32::MAX {
                    return Err(status::INVALID_STATE);
                }
                Ok(v)
            }
            MmioOp::Poll32 { reg, mask, expect } => {
                for _ in 0..10_000 {
                    let v = self.pci_read32_checked(u64::from(reg))?;
                    if v == u32::MAX {
                        return Err(status::INVALID_STATE);
                    }
                    if (v & mask) == expect {
                        return Ok(v);
                    }
                }
                Err(status::TIMEOUT)
            }
        }
    }

    /// Reads `NV_PFB_PRI_MMU_CTRL` until `ready` (at most 10 000 reads), propagating PCI
    /// read errors and `u32::MAX` bus-loss reads as distinct statuses from `TIMEOUT`.
    fn poll_mmu_ctrl_checked(&self, ready: fn(u32) -> bool) -> Result<(), NvStatus> {
        for _ in 0..10_000 {
            let v = self.pci_read32_checked(u64::from(mmu_v2_pascal::NV_PFB_PRI_MMU_CTRL))?;
            if v == u32::MAX {
                return Err(status::INVALID_STATE);
            }
            if ready(v) {
                return Ok(());
            }
        }
        Err(status::TIMEOUT)
    }

    /// Reads `NV_PFB_PRI_MMU_CTRL` until `ready` (at most 10 000 reads, as the legacy poll).
    fn poll_mmu_ctrl(&self, ready: fn(u32) -> bool) -> bool {
        self.poll_mmu_ctrl_checked(ready).is_ok()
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
                    if v == u32::MAX || (v & mask) == expect {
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

    fn wait_pascal_bar1_bind(&self) -> bool {
        use nv_rs_core::mmu::bar1_setup::BIND_STATUS;

        for _ in 0..1000 {
            let Some(word) = self.read_pascal_register(BIND_STATUS) else {
                return false;
            };
            if word & 3 == 0 {
                return true;
            }
            unsafe { nv_rs_os_busy_us(1) };
        }
        false
    }

    fn restore_pascal_userd_bar1(&mut self) -> Result<(), i32> {
        use nv_rs_core::{fifo::load::BAR1_USERD_BASE, mmu::bar1_setup::BAR1_BLOCK};

        let Some(binding) = self.pascal_userd_bar1.as_mut() else {
            return Ok(());
        };
        binding.ready = false;
        let binding = *binding;
        let userd = self.write_pascal_register(u64::from(BAR1_USERD_BASE), binding.previous_userd);
        let block = self.write_pascal_register(u64::from(BAR1_BLOCK), binding.previous_block);
        userd.and(block)?;
        if !self.pascal_userd_registers_restored() {
            return Err(-5);
        }
        self.flush_pascal_bar1()?;
        self.pascal_userd_bar1 = None;
        Ok(())
    }

    fn pascal_userd_registers_restored(&self) -> bool {
        use nv_rs_core::{fifo::load::BAR1_USERD_BASE, mmu::bar1_setup::BAR1_BLOCK};

        self.pascal_userd_bar1.is_some_and(|binding| {
            self.wait_pascal_bar1_bind()
                && self.read_pascal_register(BAR1_BLOCK) == Some(binding.previous_block)
                && self.read_pascal_register(BAR1_USERD_BASE) == Some(binding.previous_userd)
        })
    }

    fn read_pci_checked(&self, reg: u64) -> Option<u32> {
        let mut value = 0;
        (!self.pci.is_null() && unsafe { nv_rs_pci_read32(self.pci, reg, &mut value) } == 0)
            .then_some(value)
    }

    fn read_pascal_register(&self, reg: u32) -> Option<u32> {
        self.read_pci_checked(u64::from(reg))
            .filter(|&value| value != u32::MAX && value >> 20 != 0xbad)
    }

    fn write_pascal_register(&self, reg: u64, value: u32) -> Result<(), i32> {
        if self.pci.is_null() {
            return Err(-19);
        }
        match unsafe { nv_rs_pci_write32(self.pci, reg, value) } {
            0 => Ok(()),
            error => Err(error),
        }
    }

    fn fill_pascal_bar0(&self, reg: u64, value: u32, count: u32) -> Result<(), i32> {
        if self.pci.is_null() {
            return Err(-19);
        }
        match unsafe { nv_rs_pci_bar0_fill32(self.pci, reg, value, count) } {
            0 => Ok(()),
            error => Err(error),
        }
    }

    fn flush_pascal_bar1(&self) -> Result<(), i32> {
        self.write_pascal_register(BUS_FLUSH_REG, 1)?;
        for _ in 0..10_000 {
            let value = self.read_pascal_register(BUS_FLUSH_REG as u32).ok_or(-5)?;
            if value & 3 == 0 {
                return Ok(());
            }
        }
        Err(-110)
    }

    #[inline(never)]
    fn pramin_read32_checked(&self, phys: u64) -> Option<u32> {
        let saved = self.read_pascal_register(PRAMIN_WIN_REG as u32)?;
        let window = (phys >> 16) as u32;
        let word = self.write_pascal_register(PRAMIN_WIN_REG, window).ok()
            .filter(|_| self.read_pascal_register(PRAMIN_WIN_REG as u32) == Some(window))
            .and_then(|_| self.read_pci_checked(PRAMIN_BASE + (phys & 0xffff)));
        self.write_pascal_register(PRAMIN_WIN_REG, saved).ok()?;
        (self.read_pascal_register(PRAMIN_WIN_REG as u32) == Some(saved)).then_some(word).flatten()
    }

    fn gp107_program_main_compute_preemption(&self, main: u64, mode: ComputePreemptMode) -> bool {
        use nv_rs_core::gpu::pascal_cilp as cilp;
        let effective = cilp::main_compute_mode(mode, self.gp100_cilp_on());
        let write = |mode: ComputePreemptMode| {
            write_pramin_word_verified(
                main + GP107_MAIN_COMPUTE_PREEMPTION_OFFSET,
                mode as u32,
                |reg| self.read_pci_checked(reg),
                |reg, value| self.write_pascal_register(reg, value).is_ok(),
                || self.flush_pascal_bar1().is_ok(),
            )
        };
        if effective != ComputePreemptMode::Cilp {
            return write(effective);
        }
        // gp100_cilp: a MAIN that does not take CILP runs CTA, as without the parameter.
        if write(ComputePreemptMode::Cilp) {
            return true;
        }
        let cta = write(ComputePreemptMode::Cta);
        unsafe { nv_rs_bringup_note(self.pci, cilp::NOTE_CILP_FALLBACK, if cta { 1 } else { 2 }) };
        cta
    }

    /// `gp100_cilp` is set, the chip is a GP100 and the signed Pascal owner runs it
    /// (`nv_rs_core::gpu::pascal_cilp`). Off: every path is as before the parameter.
    fn gp100_cilp_on(&self) -> bool {
        nv_rs_core::gpu::pascal_cilp::cilp_allowed(
            unsafe { nv_rs_gp100_cilp() },
            self.arch_mode == EngineArchMode::Pascal(ChipId::Gp100),
            self.has_gp107_graphics(),
        )
    }

    /// `gp100_cilp`: zero the MAIN save counters of a new context, as nvgpu
    /// `gp10b_ctxsw_prog_init_ctxsw_hdr_data` does, so its teardown note counts only its own
    /// saves. A failure only costs that note its meaning (note 0x4349_0013).
    fn zero_gp100_save_counters(&self, main: u64) {
        use nv_rs_core::gpu::pascal_cilp as cilp;
        for offset in cilp::MAIN_SAVE_OP_COUNTERS {
            if !write_pramin_word_verified(
                main + offset,
                0,
                |reg| self.read_pci_checked(reg),
                |reg, value| self.write_pascal_register(reg, value).is_ok(),
                || self.flush_pascal_bar1().is_ok(),
            ) {
                unsafe { nv_rs_bringup_note(self.pci, cilp::NOTE_CILP_COUNTERS, offset as u32) };
                return;
            }
        }
    }

    /// `gp100_cilp`: note the save counters and the mode word of a group's MAIN when its slot
    /// is released (the group is off the engine by then). Reads only; the first
    /// `NOTE_CILP_TEARDOWN_LIMIT` contexts of an activation.
    #[cold]
    #[inline(never)]
    fn note_gp100_cilp_teardown(&mut self, group: u32) {
        use nv_rs_core::gpu::pascal_cilp as cilp;
        if !self.gp100_cilp_on() || self.cilp_teardown_notes >= cilp::NOTE_CILP_TEARDOWN_LIMIT {
            return;
        }
        let Some(main) = self
            .tsg_gr_ctxs
            .iter()
            .find(|ctx| ctx.active && ctx.group_id == group)
            .map(|ctx| ctx.vram)
        else {
            return;
        };
        self.cilp_teardown_notes += 1;
        let read = |offset: u64| self.pramin_read32_checked(main + offset);
        let (saves, mode_wfi) = cilp::teardown_note_values(
            read(cilp::MAIN_COMPUTE_PREEMPTION_OPTIONS),
            read(cilp::MAIN_NUM_WFI_SAVE_OPS),
            read(cilp::MAIN_NUM_CTA_SAVE_OPS),
            read(cilp::MAIN_NUM_CILP_SAVE_OPS),
        );
        unsafe {
            nv_rs_bringup_note(self.pci, cilp::NOTE_CILP_SAVES, saves);
            nv_rs_bringup_note(self.pci, cilp::NOTE_CILP_MODE_WFI, mode_wfi);
        }
    }

    #[inline(never)]
    fn copy_gp107_pramin_from_shadow(&self, dst: u64, words: &[u32]) -> Result<(), i32> {
        use nv_rs_core::gpu::pramin_plan::{PraminWriteOp, PraminWritePlanner};

        let planner = PraminWritePlanner::new(dst, words).map_err(|_| -22)?;
        let saved = self.read_pascal_register(PRAMIN_WIN_REG as u32).ok_or(-5)?;
        let result = (|| {
            for op in planner {
                match op {
                    PraminWriteOp::SelectWindow(window) => {
                        self.write_pascal_register(PRAMIN_WIN_REG, window)?;
                        if self.read_pascal_register(PRAMIN_WIN_REG as u32) != Some(window) {
                            return Err(-5);
                        }
                    }
                    PraminWriteOp::ZeroRun {
                        win_offset,
                        word_count,
                    } => {
                        self.fill_pascal_bar0(PRAMIN_BASE + u64::from(win_offset), 0, word_count)?;
                    }
                    PraminWriteOp::WriteRun {
                        win_offset,
                        start_word,
                        word_count,
                    } => {
                        let base = PRAMIN_BASE + u64::from(win_offset);
                        for (index, &word) in words[start_word..start_word + word_count as usize]
                            .iter()
                            .enumerate()
                        {
                            self.write_pascal_register(base + (index as u64) * 4, word)?;
                        }
                    }
                }
            }
            Ok(())
        })();
        self.write_pascal_register(PRAMIN_WIN_REG, saved)?;
        if self.read_pascal_register(PRAMIN_WIN_REG as u32) != Some(saved) {
            return Err(-5);
        }
        result
    }

    #[inline(never)]
    fn copy_gp107_pramin(&self, dst: u64, src: u64, bytes: u64) -> Result<(), i32> {
        if (dst | src | bytes) & 3 != 0 {
            return Err(-22);
        }
        if self.has_gp107_graphics() && self.gr_ctx_vram != 0 && src == self.gr_ctx_vram {
            if let Some(words) = self.golden_shadow.words_for(src, bytes) {
                return self.copy_gp107_pramin_from_shadow(dst, words);
            }
        }
        let saved = self.read_pascal_register(PRAMIN_WIN_REG as u32).ok_or(-5)?;
        let select = |address: u64| -> Result<u64, i32> {
            let window = u32::try_from(address >> 16).map_err(|_| -22)?;
            self.write_pascal_register(PRAMIN_WIN_REG, window)?;
            if self.read_pascal_register(PRAMIN_WIN_REG as u32) != Some(window) {
                return Err(-5);
            }
            Ok(PRAMIN_BASE + (address & 0xffff))
        };
        let result = (|| {
            let mut buffer = [core::mem::MaybeUninit::<u32>::uninit(); 64];
            let mut offset = 0;
            while offset < bytes {
                let source = src + offset;
                let target = dst + offset;
                let span = (bytes - offset)
                    .min(0x1_0000 - (source & 0xffff))
                    .min(0x1_0000 - (target & 0xffff))
                    .min((buffer.len() * 4) as u64);
                let words = &mut buffer[..(span / 4) as usize];
                let source_reg = select(source)?;
                for (index, word) in words.iter_mut().enumerate() {
                    word.write(self.read_pci_checked(source_reg + index as u64 * 4).ok_or(-5)?);
                }
                let target_reg = select(target)?;
                for (index, word) in words.iter().enumerate() {
                    self.write_pascal_register(
                        target_reg + index as u64 * 4,
                        unsafe { word.assume_init() },
                    )?;
                }
                offset += span;
            }
            Ok(())
        })();
        self.write_pascal_register(PRAMIN_WIN_REG, saved)?;
        if self.read_pascal_register(PRAMIN_WIN_REG as u32) != Some(saved) {
            return Err(-5);
        }
        result
    }

    #[inline(never)]
    fn pramin_zero_pascal_checked(&self, phys: u64, bytes: u64) -> Result<(), i32> {
        use nv_rs_core::gpu::pramin_plan::PraminWindowSpanIter;

        let spans = PraminWindowSpanIter::new(phys, bytes).map_err(|_| -22)?;
        let saved = self.read_pascal_register(PRAMIN_WIN_REG as u32).ok_or(-5)?;
        let result = (|| {
            for span in spans {
                self.write_pascal_register(PRAMIN_WIN_REG, span.window)?;
                if self.read_pascal_register(PRAMIN_WIN_REG as u32) != Some(span.window) {
                    return Err(-5);
                }
                self.fill_pascal_bar0(
                    PRAMIN_BASE + u64::from(span.win_offset),
                    0,
                    span.word_count,
                )?;
            }
            Ok(())
        })();
        self.write_pascal_register(PRAMIN_WIN_REG, saved)?;
        if self.read_pascal_register(PRAMIN_WIN_REG as u32) != Some(saved) {
            return Err(-5);
        }
        result
    }

    #[inline(never)]
    fn pramin_verify_zero_pascal_checked(&self, phys: u64, bytes: u64) -> Result<(), i32> {
        nv_rs_core::gpu::pramin_plan::verify_zero_pascal_with(
            phys,
            bytes,
            || self.read_pascal_register(PRAMIN_WIN_REG as u32),
            |window| self.write_pascal_register(PRAMIN_WIN_REG, window),
            |win_offset| self.read_pci_checked(PRAMIN_BASE + u64::from(win_offset)),
        )
    }

    /// The check after `clear_pascal_userd_block` zeroed and flushed a USERD page: the first,
    /// the last and one moving word of each 512-byte slot (24 of 1024 words), through the same
    /// checked window select and restore as the full check, which it falls back to for a page
    /// that is not a whole number of slots. The fill's own status, the window read back and
    /// the flush are checked before it; every slot is zeroed again, flushed and checked at its
    /// first and last word by `userd_clear` before a channel uses it.
    fn pramin_verify_zero_userd_page(&self, page: u64, bytes: u64) -> Result<(), i32> {
        use nv_rs_core::gpu::pramin_plan::{userd_page_check_offsets, verify_zero_words_pascal_with};

        let slot = nv_rs_core::fifo::USERD_BYTES as u32;
        let Some(offsets) = u32::try_from(bytes)
            .ok()
            .and_then(|bytes| userd_page_check_offsets(bytes, slot))
        else {
            return self.pramin_verify_zero_pascal_checked(page, bytes);
        };
        verify_zero_words_pascal_with(
            page,
            offsets,
            || self.read_pascal_register(PRAMIN_WIN_REG as u32),
            |window| self.write_pascal_register(PRAMIN_WIN_REG, window),
            |win_offset| self.read_pci_checked(PRAMIN_BASE + u64::from(win_offset)),
        )
    }

    /// `uvm_pt_vidmem`: the activation number when this engine can hold UVM client page tables
    /// in video memory (a live Pascal engine), else `None`.
    pub fn uvm_pt_vidmem_epoch(&self) -> Option<u32> {
        (self.active
            && !self.pci.is_null()
            && self.uvm_pt_epoch != 0
            && matches!(self.arch_mode, EngineArchMode::Pascal(_)))
        .then_some(self.uvm_pt_epoch)
    }

    /// `uvm_pt_vidmem`: one 4 KiB page of video memory for a UVM client page table, from the
    /// internal top-down allocator, inside `[vram_floor, vram_end)`, which `flush_tlb` treats
    /// as video memory.
    /// Not zeroed here: the caller writes the whole page before anything points at it.
    pub fn alloc_uvm_pt_page(&mut self) -> Option<u64> {
        self.uvm_pt_vidmem_epoch()?;
        let saved = self.vram_cursor;
        let page = self.alloc_vram(0x1000, 0x1000)?;
        if page < self.vram_floor || page >= self.vram_end {
            self.arena_rollback(saved, page);
            return None;
        }
        Some(page)
    }

    /// `uvm_pt_vidmem`: writes `count` words, `word(0..count)`, at `phys` through the PRAMIN
    /// window with the discipline of [`Self::pramin_zero_pascal_checked`] (window saved, each
    /// selection read back, the saved window restored and read back) and reads the last word
    /// back. The range must not cross a 64 KiB window (a page-table page never does).
    #[inline(never)]
    pub fn write_uvm_pt_words(
        &self,
        phys: u64,
        count: usize,
        word: &mut dyn FnMut(usize) -> u32,
    ) -> Result<(), i32> {
        if count == 0 {
            return Ok(());
        }
        let bytes = count as u64 * 4;
        if phys & 3 != 0 || (phys & 0xffff) + bytes > 0x1_0000 {
            return Err(-22);
        }
        self.uvm_pt_vidmem_epoch().ok_or(-19)?;
        let saved = self.read_pascal_register(PRAMIN_WIN_REG as u32).ok_or(-5)?;
        let result = (|| {
            let window = u32::try_from(phys >> 16).map_err(|_| -22)?;
            self.write_pascal_register(PRAMIN_WIN_REG, window)?;
            if self.read_pascal_register(PRAMIN_WIN_REG as u32) != Some(window) {
                return Err(-5);
            }
            let base = PRAMIN_BASE + (phys & 0xffff);
            let mut last = 0;
            for index in 0..count {
                last = word(index);
                self.write_pascal_register(base + index as u64 * 4, last)?;
            }
            if self.read_pci_checked(base + (count as u64 - 1) * 4) != Some(last) {
                return Err(-5);
            }
            Ok(())
        })();
        self.write_pascal_register(PRAMIN_WIN_REG, saved)?;
        if self.read_pascal_register(PRAMIN_WIN_REG as u32) != Some(saved) {
            return Err(-5);
        }
        result
    }

    /// `uvm_pt_vidmem`: the FB flush that makes PRAMIN page-table writes visible to the MMU
    /// before a TLB invalidate.
    pub fn flush_uvm_pt(&self) -> Result<(), i32> {
        self.uvm_pt_vidmem_epoch().ok_or(-19)?;
        self.flush_pascal_bar1()
    }

    /// `uvm_pt_vidmem` diagnostics as a bringup note of this GPU.
    pub fn uvm_pt_note(&self, code: u32, value: u32) {
        if !self.pci.is_null() {
            unsafe { nv_rs_bringup_note(self.pci, code, value) };
        }
    }

    /// hwtest 8: record a bring-up note from anywhere in the engine (no-op without a BAR0
    /// handle). Same sink as the `note` closures in `activate_legacy`/`run_gm107_golden`.
    #[inline(never)]
    pub fn note_bringup(&self, code: u32, value: u32) {
        if !self.pci.is_null() {
            unsafe { nv_rs_bringup_note(self.pci, code, value) };
        }
    }

    /// Wait for usable MMU register state and bounded queue progress.
    fn wait_pascal_mmu(&self, mask: u32) -> Result<(), i32> {
        for _ in 0..10_000 {
            let state = self
                .read_pascal_register(mmu_v2_pascal::NV_PFB_PRI_MMU_CTRL)
                .ok_or(-5)?;
            if state & mask != 0 {
                return Ok(());
            }
            unsafe { nv_rs_os_busy_us(1) };
        }
        Err(-110)
    }

    /// Publish this BAR's new, VRAM-backed root to the HUB TLB before CPU access.
    #[inline(never)]
    fn invalidate_pascal_bar1(&self, table: u64) -> Result<(), i32> {
        self.wait_pascal_mmu(0x00ff_0000)?;
        let ops = mmu_v2_pascal::encode_tlb_invalidate_mmio(mmu_v2_pascal::TlbInvalidateParams {
            pdb_phys: table,
            pdb_is_sysmem: false,
            all_va: true,
            all_pdb: false,
            replay_mode: 0,
            sys_membar: true,
            ack_type: 1,
            cache_level: 0,
        });
        for op in &ops[..3] {
            let MmioOp::Write32 { reg, mut val } = *op else {
                return Err(-22);
            };
            if reg == mmu_v2_pascal::NV_PFB_PRI_MMU_INVALIDATE {
                val |= 1 << 2; // HUB_ONLY (BAR address space)
            }
            let rc = unsafe { nv_rs_pci_write32(self.pci, u64::from(reg), val) };
            if rc != 0 {
                return Err(rc);
            }
        }
        self.wait_pascal_mmu(1 << 15)?;
        self.flush_pascal_bar1()
    }

    /// Verify the reserved pool before making a BAR1 USERD base visible to PFIFO.
    #[inline(never)]
    fn bind_pascal_userd_bar1(&mut self, data: u64, bytes: u64) -> Result<(), i32> {
        use nv_rs_core::gpu::legacy_hal::mmu_v2_pascal::Bar1VramSpan as Span;
        use nv_rs_core::mmu::{bar1_setup::BAR1_BLOCK, ramin};

        let reg = u64::from(BAR1_BLOCK);
        let previous = self.read_pascal_register(BAR1_BLOCK).ok_or(-5)?;
        let userd_reg = u64::from(nv_rs_core::fifo::load::BAR1_USERD_BASE);
        let previous_userd = self.read_pascal_register(userd_reg as u32).ok_or(-5)?;
        if self.pascal_userd_bar1.is_some()
            || previous & (1 << 31) != 0
            || previous_userd & (1 << 28) != 0
            || !self.wait_pascal_bar1_bind()
        {
            return Err(-16);
        }
        let mut aperture = 0;
        if unsafe { nv_rs_pci_bar1_bytes(self.pci, &mut aperture) } != 0
            || Span::VA + bytes > aperture
        {
            return Err(-22);
        }
        let table = self
            .alloc_vram(Span::TABLE_BYTES + Span::PAGE, Span::PAGE)
            .ok_or(-12)?;
        let layout = Span::new(table, data, bytes).ok_or(-22)?;
        let instance = table + Span::TABLE_BYTES;
        let pdb = ramin::encode_pdb(
            Some(ramin::RootDescriptor {
                dma_address: table,
                aperture: ramin::Aperture::Video,
                volatile: false,
            }),
            ramin::Target::Base,
            false,
            ramin::BaseFeatures {
                version2: true,
                big_page_64k: true,
            },
        )
        .map_err(|_| -22)?;
        self.pramin_zero_pascal_checked(table, Span::TABLE_BYTES + Span::PAGE)?;
        for (offset, word) in layout.directories() {
            self.pramin_write64(table + offset, word);
        }
        for page in 0..(bytes / Span::PAGE) as u16 {
            let (offset, word) = layout.pte(page).ok_or(-22)?;
            self.pramin_write64(table + offset, word);
        }
        self.pramin_write32(instance + u64::from(pdb.low.offset), pdb.low.value);
        self.pramin_write32(instance + u64::from(pdb.high.offset), pdb.high.value);
        let limit = Span::VA + bytes - 1;
        self.pramin_write64(instance + 0x208, limit);
        let samples = [(0x400, 0x73c1_0001), (bytes - 4, 0x73c1_0002)];
        for (off, value) in samples {
            self.pramin_write32(data + off, value);
        }
        let flushed = self.flush_pascal_bar1();
        let valid = flushed.is_ok()
            && self.pramin_read32_checked(instance + u64::from(pdb.low.offset))
                == Some(pdb.low.value)
            && self.pramin_read32_checked(instance + u64::from(pdb.high.offset)) == Some(pdb.high.value)
            && self.pramin_read32_checked(instance + 0x208) == Some(limit as u32)
            && self.pramin_read32_checked(instance + 0x20c) == Some((limit >> 32) as u32)
            && self.pascal_bar1_tables_match(&layout, table, bytes)
            && samples
                .iter()
                .all(|&(off, expected)| self.pramin_read32_checked(data + off) == Some(expected));
        unsafe { nv_rs_bringup_note(self.pci, 0x4c47_007a, u32::from(valid)) };
        let mapped = if valid {
            unsafe { nv_rs_pci_bar1_map(self.pci, Span::VA, bytes) }
        } else {
            -5
        };
        if mapped != 0 {
            for (off, _) in samples {
                self.pramin_write32(data + off, 0);
            }
            self.flush_bus();
            return Err(mapped);
        }

        let bind = (1 << 31) | (instance >> 12) as u32;
        let userd = (1 << 28) | (Span::VA >> 12) as u32;
        self.pascal_userd_bar1 = Some(PascalUserdBar1 {
            data,
            bytes,
            previous_block: previous,
            previous_userd,
            programmed_block: bind,
            programmed_userd: userd,
            ready: false,
        });
        let result = (|| {
            self.write_pascal_register(reg, bind)?;
            if !self.wait_pascal_bar1_bind() || self.read_pascal_register(BAR1_BLOCK) != Some(bind) {
                return Err(-5);
            }
            let invalidate = self.invalidate_pascal_bar1(table);
            unsafe {
                nv_rs_bringup_note(self.pci, 0x4c47_007b, invalidate.err().unwrap_or(0) as u32)
            };
            invalidate?;
            for (off, expected) in samples {
                let mut value = 0;
                let rc = unsafe { nv_rs_pci_bar1_read32(self.pci, off, &mut value) };
                unsafe { nv_rs_bringup_note(self.pci, 0x4c47_0072, value) };
                if rc != 0 || value != expected {
                    return Err(-5);
                }
                let rc = unsafe { nv_rs_pci_bar1_write32(self.pci, off, !expected) };
                if rc != 0 {
                    return Err(rc);
                }
            }
            self.flush_pascal_bar1()?;
            for (off, expected) in samples {
                let observed = self.pramin_read32_checked(data + off);
                unsafe { nv_rs_bringup_note(self.pci, 0x4c47_0073, observed.unwrap_or(u32::MAX)) };
                if observed != Some(!expected) {
                    return Err(-5);
                }
            }
            Ok(())
        })();
        unsafe { nv_rs_pci_bar1_unmap(self.pci) };
        for (off, _) in samples {
            self.pramin_write32(data + off, 0);
        }
        let flushed = self.flush_pascal_bar1();
        if let Err(error) = result.and(flushed) {
            self.restore_pascal_userd_bar1()?;
            return Err(error);
        }
        if self.write_pascal_register(userd_reg, userd).is_err()
            || self.read_pascal_register(userd_reg as u32) != Some(userd)
        {
            self.restore_pascal_userd_bar1()?;
            return Err(-5);
        }
        if let Some(binding) = &mut self.pascal_userd_bar1 {
            binding.ready = true;
        }
        unsafe { nv_rs_bringup_note(self.pci, 0x4c47_0075, userd) };
        Ok(())
    }

    #[inline(never)]
    fn pascal_bar1_tables_match(
        &self,
        layout: &mmu_v2_pascal::Bar1VramSpan,
        table: u64,
        bytes: u64,
    ) -> bool {
        use mmu_v2_pascal::Bar1VramSpan as Span;

        let matches = |offset, word: u64| {
            self.pramin_read32_checked(table + offset) == Some(word as u32)
                && self.pramin_read32_checked(table + offset + 4) == Some((word >> 32) as u32)
        };
        layout
            .directories()
            .into_iter()
            .all(|(offset, word)| matches(offset, word))
            && (0..(bytes / Span::PAGE) as u16).all(|page| {
                layout
                    .pte(page)
                    .is_some_and(|(offset, word)| matches(offset, word))
            })
    }

    pub(crate) fn has_pascal_userd_bar1(&self) -> bool {
        self.pascal_userd_bar1.is_some()
    }

    fn live_pascal_userd(&self) -> Option<PascalUserdBar1> {
        use nv_rs_core::{fifo::load::BAR1_USERD_BASE, mmu::bar1_setup::BAR1_BLOCK};

        let binding = self.pascal_userd_bar1?;
        (self.active
            && binding.ready
            && self.read_pascal_register(BAR1_BLOCK) == Some(binding.programmed_block)
            && self.read_pascal_register(BAR1_USERD_BASE) == Some(binding.programmed_userd))
            .then_some(binding)
    }

    pub(crate) fn pascal_userd_offset(&self, address: u64, length: u64, block: u32) -> Option<u64> {
        use nv_rs_core::gpu::legacy_hal::mmu_v2_pascal::Bar1VramSpan as Span;

        let binding = self.live_pascal_userd()?;
        let delta = address.checked_sub(binding.data)?;
        let slot_bytes = nv_rs_core::fifo::USERD_BYTES as u64;
        let pool_bytes = u64::from(self.num_channels) * slot_bytes;
        (length != 0
            && delta < pool_bytes
            && delta / Span::PAGE == u64::from(block)
            && length <= slot_bytes - delta % slot_bytes
            && length <= pool_bytes - delta)
            .then_some(Span::VA + delta)
    }

    #[inline(never)]
    fn init_pascal_userd_bar1(&mut self, chip: ChipId) -> Result<(), i32> {
        use nv_rs_core::gpu::mc_load::PMC_ENABLE;
        const PMC_ENABLE_PFIFO: u32 = 1 << 8;
        const PFIFO_INTR: u32 = 0x2100;
        use mmu_v2_pascal::Bar1VramSpan as Span;

        if !matches!(chip, ChipId::Gp100 | ChipId::Gp104 | ChipId::Gp107) {
            return Ok(());
        }
        let pmc = self.read_pascal_register(PMC_ENABLE).ok_or(-5)?;
        if pmc & PMC_ENABLE_PFIFO == 0 || self.read_pascal_register(PFIFO_INTR).is_none() {
            return Err(-95);
        }
        let bytes = (u64::from(self.num_channels) * nv_rs_core::fifo::USERD_BYTES as u64)
            .next_multiple_of(Span::PAGE);
        if bytes == 0 || bytes > Span::VA {
            return Err(-22);
        }
        let cursor = self.vram_cursor;
        let data = self.alloc_vram(bytes, Span::PAGE).ok_or(-12)?;
        let result = self.bind_pascal_userd_bar1(data, bytes);
        if result.is_err() && self.pascal_userd_bar1.is_none() {
            self.vram_cursor = cursor;
        }
        result
    }

    /// Activates the live engine for a Maxwell (`GM107`–`GM206`) or Pascal (`GP100`–`GP108`)
    /// GPU using `nv_rs_core::gpu::legacy_hal`.
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    pub fn activate_legacy(
        &mut self,
        gpu_id: u32,
        pci: *mut c_void,
        profile: &'static LegacyChipProfile,
        main_ctx_size: u64,
        vram_bytes: u64,
        vram_probed: bool,
        graphics: Option<&crate::gp107_firmware::Gp107RuntimeResources>,
        golden_image: Option<&[u8]>,
    ) -> Result<(), i32> {
        self.golden_shadow.clear_and_free();
        self.gpu_id = gpu_id;
        self.pci = pci;
        self.uvm_pt_epoch = UVM_PT_EPOCH.fetch_add(1, Ordering::Relaxed).wrapping_add(1).max(1);
        // 29ar: Maxwell has no 2 MiB pages; a HUGE answer made CUDA place its next allocation
        // inside the rounded-up previous one (cuMemAlloc -> 208 ALREADY_MAPPED). The RM API
        // sets that per request from the GPU's architecture (`memory::HugePageScope`).
        self.arch_mode = if profile.id.is_maxwell() {
            EngineArchMode::Maxwell(profile.id)
        } else {
            EngineArchMode::Pascal(profile.id)
        };
        self.num_channels = profile.max_channels;
        let (mut cursor, mut floor, _video_last) =
            nv_rs_core::mmu::vram::legacy_vram_window(vram_bytes);
        // GP100 signed runtime with `gp100_vram_reserve` 1, 2 or 3: the smaller arena below the
        // shadow the firmware was placed at (`adapter_start::try_gp100_signed_runtime` read the
        // same layout). 0 keeps the window above, bit for bit.
        let reserve = crate::adapter_start::gp100_vram_reserve();
        if let Some(saved) = graphics.filter(|_| profile.id == ChipId::Gp100 && reserve != 0) {
            let layout = nv_rs_core::mmu::vram::gp100_vram_layout(vram_bytes, reserve);
            if layout.shadow != saved.vram_limit {
                // The two reads disagree: refuse rather than place the arena by guess.
                self.pci = core::ptr::null_mut();
                self.gpu_id = 0;
                return Err(-22);
            }
            cursor = layout.arena_top;
            floor = layout.arena_floor;
        }
        // GM107 (Tesla M10, 8 GiB a die): a 256 MiB engine window instead of 512 MiB leaves
        // CUDA 256 MiB more per die; measured enough for 4-die llama.cpp/Inkling runs.
        if profile.id == ChipId::Gm107 && vram_bytes >= 512 * 1024 * 1024 {
            floor = vram_bytes.saturating_sub(legacy_engine_reserve(vram_bytes));
        }
        self.vram_floor = floor;
        self.vram_end = if vram_bytes == 0 {
            16 * 1024 * 1024 * 1024
        } else {
            vram_bytes
        };
        self.vram_cursor = graphics.map_or(cursor, |saved| cursor.min(saved.vram_limit));
        // Closed until this activation is published below: no page of an earlier arena.
        self.arena_pages.close();
        let arena_top = self.vram_cursor;
        if !profile.id.is_maxwell() {
            self.arena.start(self.vram_cursor, floor);
        }
        if graphics.is_some() && self.vram_cursor <= floor {
            self.pci = core::ptr::null_mut();
            self.gpu_id = 0;
            return Err(-12);
        }
        if vram_probed {
            if let Err(error) = self.init_pascal_userd_bar1(profile.id) {
                unsafe { nv_rs_bringup_note(pci, 0x4c47_0074, error as u32) };
                // On an uncertain rollback, abort before publishing the engine.
                if graphics.is_some() || self.has_pascal_userd_bar1() {
                    let _ = self.restore_pascal_userd_bar1();
                    self.pci = core::ptr::null_mut();
                    if self.pascal_userd_bar1.is_none() {
                        self.gpu_id = 0;
                    }
                    return Err(error);
                }
            }
        }
        if graphics.is_some() {
            let bytes = 0x1000 + 2 * MAX_RUNLISTS as u64 * RUNLIST_BYTES;
            // Every allocation below is a whole number of pages. Account for all
            // of them before publishing a graphics engine with missing queues.
            let lowest = (self.vram_cursor & !0xfff).checked_sub(bytes);
            if lowest.is_none_or(|address| address < self.vram_floor.max(0x1000)) {
                let _ = self.restore_pascal_userd_bar1();
                self.pci = core::ptr::null_mut();
                if self.pascal_userd_bar1.is_none() {
                    self.gpu_id = 0;
                }
                return Err(-12);
            }
        }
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
            self.runlist_pending[rl] = [false; 2];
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
        self.gp107_graphics = graphics.copied();
        if let Some(saved) = graphics {
            self.gr_ctx_vram = saved.template;
            if let Some(bytes) = golden_image {
                if bytes.len() as u64 == main_sz {
                    let _ = self
                        .golden_shadow
                        .populate_from_bytes(saved.template, bytes);
                }
            }
        } else if let Some(ctx_vram) = self.alloc_vram(main_sz, 0x1000) {
            self.pramin_zero(ctx_vram, main_sz);
            self.gr_ctx_vram = ctx_vram;
        }
        // `uvm_pt_epoch` is new for this activation (above), so the list holds nothing old.
        self.arena_pages.open(self.uvm_pt_epoch, floor, arena_top);
        self.gr_ctx_kept = 0;
        self.cilp_teardown_notes = 0;
        self.cilp_fecs_intr1 = 0;
        if self.arena.watching() {
            let (used, _) = self.arena.usage(self.vram_cursor);
            let used = nv_rs_core::mmu::vram::note_bytes(used);
            unsafe { nv_rs_bringup_note(pci, NOTE_ARENA_FIXED, used) };
        }
        // Channels with RM-owned USERD (chid * 512 from VRAM 0, reached through BAR1) need
        // NV_PFIFO_BAR1_BASE (0x2254) valid (bit 28). [O] Without it a GM107 raises
        // BIND_ERROR 2 (SNOOP_WITHOUT_BAR1) and the runlist never leaves PENDING; stock
        // leaves 0x10000000 here.
        if self.arch_mode.is_maxwell() {
            self.wr32(0x2254, 0x1000_0000);
            self.program_gm10x_sysmem_flush();
        }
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
        Ok(())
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
                5 => {
                    let _ = self.flush_tlb(self.golden_pdb);
                }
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
        let Ok(Some((pde, _))) = self.uvm_create_vas() else {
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
        let Ok(Some((pde, _))) = self.uvm_create_vas() else {
            return false;
        };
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
        let st = gr_golden::gm107_fecs_bind(self, inst);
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
        let st = gr_golden::gm107_fecs_golden_save(self, inst);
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
        let st = gr_golden::gm107_fecs_unload_ctx(self, inst);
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
        // Memory clock to P0 (default; `gm107_mclk=0` skips it): boot the PMU, replay stock commands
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
            if v != u32::MAX {
                self.wr32(reg, v | 0x4000_0000);
            }
        }
        // Acknowledge PGRAPH_INTR and ensure PGRAPH_FIFO is enabled.
        for _ in 0..16 {
            let gr_intr = self.rd32(0x40_0100);
            if gr_intr == 0 || gr_intr == u32::MAX {
                break;
            }
            self.wr32(0x40_0100, gr_intr);
            let ctl = self.rd32(0x40_0500);
            if ctl != u32::MAX && (ctl & 1) == 0 {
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
        if sched == u32::MAX {
            return (u32::MAX, u32::MAX, u32::MAX);
        }
        self.wr32(SCHED_DISABLE_REG, sched | rl_bit);

        // 2. Cancel any remaining stalled replayable faults if HUB fault bit (bit 9) is asserted,
        //    and clear `NV_PFB_PRI_MMU_FAULT_STATUS` (`0x100e60` bit 31 = VALID_CLEAR).
        let pmc0 = self.rd32(0x100);
        if pmc0 != u32::MAX && (pmc0 & 0x200) != 0 {
            for _ in 0..10_000 {
                let v = self.rd32(0x10_0c80);
                if v == u32::MAX || (v & 0x00ff_0000) != 0 {
                    break;
                }
            }
            self.wr32(0x10_0cb8, 0);
            self.wr32(0x10_0cec, 0);
            // TRIGGER | ALL_VA | ALL_PDB | REPLAY_CANCEL_GLOBAL (4<<3) | SYS_MEMBAR | ACK_GLOBALLY
            self.wr32(0x10_0cbc, 0x8000_00e3);
            for _ in 0..10_000 {
                let v = self.rd32(0x10_0c80);
                if v == u32::MAX || (v & 0x8000) != 0 {
                    break;
                }
            }
        }
        // `0x100e60` is the GV100 HUB MMU fault status; it does not exist on GM10x, where
        // touching it raises a PRI timeout (ringmaster 0x120058 bit 8, error 0xbadf1100 at
        // 0x122120) that is never acknowledged (claude hwtest 27b).
        let fstat = if self.arch_mode.is_maxwell() { 0 } else { self.rd32(0x10_0e60) };
        if fstat != 0 && fstat != u32::MAX {
            self.wr32(0x10_0e60, 0x8000_0000);
        }
        self.rc_clear_pgraph_exceptions();

        // 3. Isolate the faulted engine in PFIFO (`_nv028316rm` -> `_nv028297rm`):
        //    mask `NV_PFIFO_INTR_EN_0` bit 28 (`0x2140`), trigger `0x2a30 + eng*4 = 0x100`,
        //    poll & W1C `0x259c`, then restore `0x2140`.
        let eng_reg = 0x2a30u64 + u64::from(runlist & 31) * 4;
        let saved_intr_en = self.rd32(0x2140);
        if saved_intr_en == u32::MAX {
            let cur_sched = self.rd32(SCHED_DISABLE_REG);
            if cur_sched != u32::MAX {
                self.wr32(SCHED_DISABLE_REG, cur_sched & !rl_bit);
            }
            return (u32::MAX, u32::MAX, u32::MAX);
        }
        self.wr32(0x2140, saved_intr_en & 0xefff_ffff);
        self.wr32(eng_reg, 0x100);
        for _ in 0..10_000 {
            let fault_id = self.rd32(0x259c);
            if fault_id == u32::MAX {
                break;
            }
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
            if reset_rc == 0 {
                self.golden_shadow.clear_and_free();
            } else {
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
            let v = self.rd32(MMU_INVALIDATE_REG);
            if v == u32::MAX || v & 0x8000_0000 == 0 {
                break;
            }
        }
        self.wr32(MMU_INVALIDATE_REG, 0x8000_00c3);
        for _ in 0..10_000 {
            let v = self.rd32(MMU_INVALIDATE_REG);
            if v == u32::MAX || v & 0x8000_0000 == 0 {
                break;
            }
        }
        self.flush_bus();
        self.arm_pgraph_irq();

        // 6. Preempt the runlist (`0x2638`) and re-enable scheduling (`0x2630`).
        self.wr32(RUNLIST_PREEMPT_REG, rl_bit);
        for _ in 0..50_000 {
            let v = self.rd32(RUNLIST_PREEMPT_REG);
            if v == u32::MAX || (v & rl_bit) == 0 {
                break;
            }
            unsafe { nv_rs_os_busy_us(1) };
        }
        let sched = self.rd32(SCHED_DISABLE_REG);
        if sched != u32::MAX {
            self.wr32(SCHED_DISABLE_REG, sched & !rl_bit);
        }

        // 5. Acknowledge PFIFO runlist and top-level PFIFO interrupts.
        let rl_evt = self.rd32(0x2a00);
        if rl_evt != 0 && rl_evt != u32::MAX {
            self.wr32(0x2a00, rl_evt);
        }
        let fifo = self.rd32(0x2100);
        if fifo != u32::MAX {
            if (fifo & 1) != 0 {
                let _ = self.rd32(0x252c);
            }
            let fifo_w1c = fifo & !0x4000_0000;
            if fifo_w1c != 0 {
                self.wr32(0x2100, fifo_w1c);
            }
        }
        self.flush_bus();
        let _ = nv_rs_core::gpu::gr_golden::wait_gr_idle(self);
        (
            self.rd32(0x40_0700),
            self.rd32(0x40_9b00),
            self.rd32(0x2640),
        )
    }

    /// GP100 polled path: one rate-limited `Xid-like` line per PBDMA error, MMU fault unit and
    /// other PFIFO error, read before `clear_pfifo_pbdma_intrs` clears them. With SCHED_ERROR
    /// the `fifo` line also carries 0x254c, 0x2640, 0x2634 and 0x262c. Reads only.
    #[inline(never)]
    fn log_gp100_fifo_faults(&self, fifo: u32) {
        use nv_rs_core::gpu::rc_recovery::gp100_polled as p;
        // Only the PBDMAs flagged pending in 0x25a0 (nouveau gf100_fifo_intr_pbdma), so that
        // PRI-error reads of absent units are never logged as faults.
        let pending = if (fifo & p::FIFO_PBDMA) != 0 {
            p::valid_mask(self.rd32(0x25a0))
        } else {
            0
        };
        if pending != 0 {
            for unit in 0..14u64 {
                if (pending & (1 << unit)) == 0 {
                    continue;
                }
                let base = unit * 0x2000;
                let intr0 = p::valid_mask(self.rd32(0x4_0108 + base));
                let intr1 = p::valid_mask(self.rd32(0x4_0148 + base));
                if intr0 == 0 && intr1 == 0 {
                    continue;
                }
                let chid = self.rd32(0x4_0120 + base) & 0xfff;
                let addr = self.rd32(0x4_00c0 + base);
                let data = self.rd32(0x4_00c4 + base);
                unsafe {
                    nv_rs_xid_like_log(
                        self.pci, p::KIND_PBDMA, unit as u32, intr0, intr1, chid, addr, data,
                    );
                }
            }
        }
        if (fifo & p::FIFO_MMU_FAULT) != 0 {
            let units = p::valid_mask(self.rd32(0x259c));
            if units != 0 {
                for unit in 0..32u64 {
                    if (units & (1 << unit)) == 0 {
                        continue;
                    }
                    let base = 0x2800 + unit * 0x10;
                    let inst = self.rd32(base);
                    let va_lo = self.rd32(base + 4);
                    let va_hi = self.rd32(base + 8);
                    let kind = self.rd32(base + 0xc);
                    unsafe {
                        nv_rs_xid_like_log(
                            self.pci, p::KIND_MMU, unit as u32, inst, va_hi, va_lo, kind, 0,
                        );
                    }
                }
            }
        }
        let other = p::fifo_error_bits(fifo);
        if other != 0 {
            // SCHED_ERROR: one read each, before the ack (nouveau `gk104_fifo_intr`):
            // 0x254c the sched error code (`gf100_fifo_intr_sched`, bits 7:0),
            // 0x2640 the GR engine status (engine 0; `gk104_engn_status`),
            // 0x2634 TSG_PREEMPT (pending bit 20, `gf100_runl_preempt_pending`),
            // 0x262c the runlists the error disabled (`gk104_runl_fault_clear`).
            let (code, gr_status, preempt, sched_off) = if (other & p::FIFO_SCHED_ERROR) != 0 {
                (
                    self.rd32(0x254c),
                    self.rd32(0x2640),
                    self.rd32(TSG_PREEMPT_REG),
                    self.rd32(0x262c),
                )
            } else {
                (0, 0, 0, 0)
            };
            unsafe {
                nv_rs_xid_like_log(
                    self.pci, p::KIND_FIFO, other, fifo, code, gr_status, preempt, sched_off,
                );
            }
        }
    }

    /// `gp100_cilp`: a FECS CTXSW_INTR1 ("CILP save done", nvgpu
    /// `gp10b_gr_intr_handle_fecs_error`) is cleared at FECS and counted (note 0x4349_0014,
    /// first and every 1024th). Returns the PGRAPH bits still worth an error line. Off: `gr_intr`.
    fn clear_gp100_cilp_intr1(&mut self, gr_intr: u32) -> u32 {
        use nv_rs_core::gpu::pascal_cilp as cilp;
        if gr_intr & cilp::PGRAPH_INTR_FECS_ERROR == 0 || !self.gp100_cilp_on() {
            return gr_intr;
        }
        let host = self.rd32(u64::from(cilp::FECS_HOST_INT_STATUS));
        let Some(clear) = cilp::fecs_intr1_clear(gr_intr, host) else {
            return gr_intr;
        };
        self.wr32(u64::from(cilp::FECS_HOST_INT_CLEAR), clear);
        self.cilp_fecs_intr1 = self.cilp_fecs_intr1.wrapping_add(1);
        if self.cilp_fecs_intr1 % 1024 == 1 {
            unsafe { nv_rs_bringup_note(self.pci, cilp::NOTE_CILP_FECS_INTR1, self.cilp_fecs_intr1) };
        }
        cilp::gr_bits_after_intr1(gr_intr, host)
    }

    /// GP100 polled path: one rate-limited `Xid-like gr` line for a PGRAPH interrupt other
    /// than NOTIFY and the software-method trap. Reads only.
    #[inline(never)]
    fn log_gp100_gr_fault(&self, gr_intr: u32) {
        use nv_rs_core::gpu::rc_recovery::gp100_polled as p;
        let bits = p::gr_error_bits(gr_intr);
        if bits == 0 {
            return;
        }
        let trap = self.rd32(0x40_0108);
        let code = self.rd32(0x40_0110);
        let addr = self.rd32(0x40_0704);
        let data = self.rd32(0x40_0708);
        let inst = self.rd32(0x40_9b00);
        unsafe { nv_rs_xid_like_log(self.pci, p::KIND_GR, bits, trap, code, addr, data, inst) };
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
        if fifo == u32::MAX {
            return;
        }
        if (fifo & 0x4000_0000) != 0 {
            let rl_evt = self.rd32(0x2a00);
            if rl_evt != 0 && rl_evt != u32::MAX {
                self.wr32(0x2a00, rl_evt);
            }
        }
        let gp100 = self.arch_mode == EngineArchMode::Pascal(ChipId::Gp100);
        if (fifo & !0x4000_0000) != 0 {
            if gp100 {
                self.log_gp100_fifo_faults(fifo);
            }
            self.clear_pfifo_pbdma_intrs();
        }
        for _ in 0..64 {
            let gr_intr = self.rd32(0x40_0100);
            if gr_intr == 0 || gr_intr == u32::MAX {
                break;
            }
            if gp100 {
                let bits = self.clear_gp100_cilp_intr1(gr_intr);
                self.log_gp100_gr_fault(bits);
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
        if self.has_gp107_graphics() {
            return self.read_pascal_register(offset).unwrap_or(u32::MAX);
        }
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

#[inline]
fn runlist_wait_loop(mut read_eng_rl: impl FnMut() -> u32, mut delay_1us: impl FnMut()) -> bool {
    for _ in 0..50_000 {
        let v = read_eng_rl();
        if v == u32::MAX {
            return false;
        }
        if (v & (1 << 20)) == 0 {
            return true;
        }
        delay_1us();
    }
    false
}

#[inline]
fn preempt_wait_loop(
    timeout_us: Option<u32>,
    mut read_preempt: impl FnMut() -> u32,
    mut delay_1us: impl FnMut(),
) -> NvStatus {
    let budget = timeout_us.unwrap_or(50_000);
    let mut elapsed = 0u32;
    loop {
        let v = read_preempt();
        if v == u32::MAX {
            return NvStatus(0x65);
        }
        if (v & (1 << 20)) == 0 {
            return status::OK;
        }
        if elapsed >= budget {
            return NvStatus(0x65);
        }
        delay_1us();
        elapsed += 1;
    }
}

/// Writes a TSG preempt only while no earlier one is pending (`0x2634` bit 20; nvgpu
/// serializes preempts and never overlaps them). A pending one first gets the normal
/// `preempt_wait_loop` budget; still pending: no write, `0x65`. A failed write:
/// `INVALID_STATE`. An all-ones read is not taken as pending (unchanged write).
#[inline]
fn preempt_issue_guarded(
    timeout_us: Option<u32>,
    mut read_preempt: impl FnMut() -> u32,
    delay_1us: impl FnMut(),
    write_preempt: impl FnOnce() -> bool,
) -> NvStatus {
    let v = read_preempt();
    if v != u32::MAX && (v & (1 << 20)) != 0 {
        let st = preempt_wait_loop(timeout_us, read_preempt, delay_1us);
        if st != status::OK {
            return st;
        }
    }
    if write_preempt() {
        status::OK
    } else {
        status::INVALID_STATE
    }
}

fn write_pramin_word_verified(
    phys: u64,
    value: u32,
    mut read: impl FnMut(u64) -> Option<u32>,
    mut write: impl FnMut(u64, u32) -> bool,
    mut flush: impl FnMut() -> bool,
) -> bool {
    let Some(saved) = read(PRAMIN_WIN_REG).filter(|&v| v != u32::MAX && v >> 20 != 0xbad) else {
        return false;
    };
    let window = (phys >> 16) as u32;
    let data = PRAMIN_BASE + (phys & 0xffff);
    let verified = write(PRAMIN_WIN_REG, window)
        && read(PRAMIN_WIN_REG) == Some(window)
        && write(data, value)
        && flush()
        && read(PRAMIN_WIN_REG) == Some(window)
        && read(data) == Some(value);
    let restored = write(PRAMIN_WIN_REG, saved) && read(PRAMIN_WIN_REG) == Some(saved);
    verified && restored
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
            1 if self.has_gp107_graphics() => {
                self.gp107_graphics.as_ref().map(|saved| saved.graphics_runlist)
            }
            // Maxwell: CE2 (engine 11) is GRCE and shares runlist 0 with GR0.
            11 if matches!(self.arch_mode, EngineArchMode::Maxwell(_)) => Some(0),
            9..=17
                if matches!(
                    self.arch_mode,
                    EngineArchMode::Pascal(ChipId::Gp100 | ChipId::Gp102 | ChipId::Gp104 | ChipId::Gp107)
                ) =>
            {
                let words = (0..64).map(|index| {
                    let offset = mmu_v1::NV_PTOP_DEVICE_INFO_BASE + index * 4;
                    let mut word = 0;
                    // Preserve BAR0 read failures instead of treating them as empty PTOP slots.
                    if unsafe { nv_rs_pci_read32(self.pci, u64::from(offset), &mut word) } == 0 {
                        word
                    } else {
                        u32::MAX
                    }
                });
                let lce = engine - 9;
                // GP100 PCIe: PTOP lists LCE 0..5, but a channel on an LCE without a PCE
                // never completes its first method; hand out only CE0..CE2 (stock present 0x07).
                if self.arch_mode == EngineArchMode::Pascal(ChipId::Gp100)
                    && (self.gp100_copy_present() >> lce) & 1 == 0
                {
                    return None;
                }
                legacy_fifo::pascal_copy_runlists(words)?[lce as usize].map(u32::from)
            }
            // GP100 has no video engine set up: refuse NVDEC and NVENC binds.
            _ if self.arch_mode.gp100_rejects_video_engine(engine) => None,
            1 | 9 | 10 => Some(0),
            11..=17 => Some(engine - 5),
            0x13 => Some(1),
            // The signed GP107 CUDA path has no verified encoder runlist or
            // firmware setup. Reject encoder allocation before submitting DMA.
            0x1b..=0x1d if matches!(self.arch_mode, EngineArchMode::Pascal(ChipId::Gp107)) => None,
            0x1b => Some(2),
            0x26 => Some(3),
            0x1c => Some(4),
            0x1d => Some(5),
            _ => None,
        }
    }

    fn uses_gp107_ramfc(&self, _gpu: u32) -> bool {
        self.arch_mode == EngineArchMode::Pascal(ChipId::Gp107)
    }

    fn uses_pascal_runtime_ramfc(&self, gpu: u32) -> bool {
        self.uses_gp107_ramfc(gpu)
            || (self.arch_mode == EngineArchMode::Pascal(ChipId::Gp100) && self.has_gp107_graphics())
    }

    fn gp107_cuda_boost(
        &mut self, gpu: u32, client: u32, handle: u32, flags: u32, duration: u32, destroy: bool,
    ) -> NvStatus {
        if !self.uses_gp107_ramfc(gpu) || !self.has_gp107_graphics() {
            return NvStatus::NOT_SUPPORTED;
        }
        NvStatus(unsafe {
            nv_rs_runtime_request_clock(self.pci, client, handle, flags, duration, destroy)
        })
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

    fn unmap_default_vram(&mut self, _gpu: u32, va: u64, size: u64) {
        self.unmap_rm_default_vram(va, size);
    }

    fn unmap_default_vram_checked(
        &mut self,
        _gpu: u32,
        va: u64,
        size: u64,
        restore_sparse: bool,
    ) -> NvStatus {
        self.unmap_rm_default_vram_checked(va, size, restore_sparse)
    }

    #[allow(clippy::too_many_arguments)]
    fn map_space_sysmem_with_flags(
        &mut self,
        _gpu: u32,
        pdb_phys: u64,
        va: u64,
        os_token: u64,
        start_page: u64,
        page_count: u64,
        pte_kind: u8,
        read_only: bool,
        volatile: bool,
        restore_sparse: bool,
    ) -> NvStatus {
        if pdb_phys != 0 || pte_kind != 0 {
            return status::NOT_SUPPORTED;
        }
        match self.map_rm_default_sysmem_with_flags(
            va,
            os_token,
            start_page,
            page_count,
            read_only,
            volatile,
            restore_sparse,
        ) {
            Ok(()) => status::OK,
            Err(st) => st,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn map_space_vram_with_flags(
        &mut self,
        _gpu: u32,
        pdb_phys: u64,
        va: u64,
        vram_phys: u64,
        size: u64,
        pte_kind: u8,
        read_only: bool,
        volatile: bool,
        restore_sparse: bool,
    ) -> NvStatus {
        if pdb_phys != 0 {
            return status::NOT_SUPPORTED;
        }
        match self.map_rm_default_vram_with_flags(
            va,
            vram_phys,
            size,
            pte_kind,
            read_only,
            volatile,
            restore_sparse,
        ) {
            Ok(()) => status::OK,
            Err(st) => st,
        }
    }

    fn clear_last_map_unconfirmed(&mut self, _gpu: u32) {
        self.last_map_unconfirmed = false;
        self.last_map_touched_ptes = false;
    }

    fn take_last_map_unconfirmed(&mut self, _gpu: u32) -> bool {
        let was = self.last_map_unconfirmed;
        self.last_map_unconfirmed = false;
        was
    }

    fn take_last_map_touched_ptes(&mut self, _gpu: u32) -> bool {
        let was = self.last_map_touched_ptes;
        self.last_map_touched_ptes = false;
        was
    }

    fn last_map_unconfirmed(&self) -> bool {
        self.last_map_unconfirmed
    }

    fn method_buffers_alloc(
        &mut self,
        _gpu: u32,
        _group: u32,
    ) -> Result<[u64; RUNQUEUES], NvStatus> {
        let b0 = self.alloc_arena_page().ok_or(status::NO_MEMORY)?;
        let Some(b1) = self.alloc_arena_page() else {
            // Nothing has seen `b0` yet; it is of this activation.
            self.release_arena_page(b0, true, self.uvm_pt_epoch);
            return Err(status::NO_MEMORY);
        };
        // A fresh and a reused page get the same content: all zero.
        self.pramin_zero(b0, 0x1000);
        self.pramin_zero(b1, 0x1000);
        Ok([b0, b1])
    }

    fn method_buffers_free(&mut self, _gpu: u32, group: u32) {
        self.note_gp100_cilp_teardown(group);
        nv_rs_core::mmu::arena_pages::gr_ctx_release(self.tsg_gr_ctxs.as_mut_slice(), group, true);
    }

    fn method_buffers_release(
        &mut self,
        gpu: u32,
        group: u32,
        buffers: [u64; RUNQUEUES],
        reusable: bool,
        epoch: u32,
    ) {
        if reusable {
            self.method_buffers_free(gpu, group);
        } else {
            // The group's GR context buffer could still be reached too: keep its slot.
            self.keep_gr_ctx(group);
        }
        for page in buffers {
            self.release_arena_page(page, reusable, epoch);
        }
    }

    fn arena_epoch(&self, _gpu: u32) -> u32 {
        self.uvm_pt_epoch
    }

    fn instance_alloc(&mut self, _gpu: u32, _channel: u32) -> Result<Instance, NvStatus> {
        let addr = self.alloc_arena_page().ok_or(status::NO_MEMORY)?;
        // A fresh and a reused page get the same content: all zero, flushed.
        self.pramin_zero(addr, 0x1000);
        self.flush_bus();
        Ok(Instance {
            address: addr,
            aperture: Aperture::Video,
        })
    }

    /// Without proof of the teardown the block is kept out of use (as before the free list).
    fn instance_free(&mut self, _gpu: u32, _channel: u32, _instance: Instance) {}

    fn instance_release(
        &mut self,
        gpu: u32,
        channel: u32,
        instance: Instance,
        reusable: bool,
        epoch: u32,
    ) {
        self.instance_free(gpu, channel, instance);
        if instance.aperture == Aperture::Video {
            self.release_arena_page(instance.address, reusable, epoch);
        }
    }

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
        if words.is_empty() {
            return status::OK;
        }
        let saved = self.rd32(PRAMIN_WIN_REG);
        let mut cur_win: Option<u32> = None;
        for &(offset, val) in words {
            let phys = instance.address + u64::from(offset);
            let win = (phys >> 16) as u32;
            if cur_win != Some(win) {
                self.wr32(PRAMIN_WIN_REG, win);
                cur_win = Some(win);
            }
            self.wr32(PRAMIN_BASE + (phys & 0xffff), val);
        }
        self.wr32(PRAMIN_WIN_REG, saved);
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

    fn pascal_userd_slot(&self, _gpu: u32, channel: u32) -> Result<Option<(u64, u64)>, NvStatus> {
        if !matches!(self.arch_mode, EngineArchMode::Pascal(ChipId::Gp100 | ChipId::Gp104 | ChipId::Gp107)) {
            return Ok(None);
        }
        let binding = self.live_pascal_userd().ok_or(status::NOT_SUPPORTED)?;
        let offset = u64::from(channel) * nv_rs_core::fifo::USERD_BYTES as u64;
        if channel >= self.num_channels || offset >= binding.bytes {
            return Err(status::INVALID_ADDRESS);
        }
        Ok(Some((binding.data, binding.data + offset)))
    }

    #[inline(never)]
    fn clear_pascal_userd_block(&mut self, _gpu: u32, userd: u64) -> NvStatus {
        use mmu_v2_pascal::Bar1VramSpan as Span;

        let Some(binding) = self.live_pascal_userd() else {
            return status::INVALID_STATE;
        };
        let page = userd & !(Span::PAGE - 1);
        if page < binding.data || page - binding.data >= binding.bytes {
            return status::INVALID_ADDRESS;
        }
        if self.pramin_zero_pascal_checked(page, Span::PAGE).is_err()
            || self.flush_pascal_bar1().is_err()
            || self.pramin_verify_zero_userd_page(page, Span::PAGE).is_err()
        {
            return status::INVALID_STATE;
        }
        status::OK
    }

    fn userd_clear(&mut self, _gpu: u32, address: u64, bytes: u32) -> NvStatus {
        let slot_bytes = nv_rs_core::fifo::USERD_BYTES as u64;
        let internal = self
            .pascal_userd_bar1
            .is_some_and(|binding| (binding.data..binding.data + binding.bytes).contains(&address));
        if internal && (u64::from(bytes) != slot_bytes || address % slot_bytes != 0) {
            return status::INVALID_ARGUMENT;
        }
        if internal {
            if self.pramin_zero_pascal_checked(address, slot_bytes).is_err()
                || self.flush_pascal_bar1().is_err()
                || self.pramin_read32_checked(address) != Some(0)
                || self.pramin_read32_checked(address + slot_bytes - 4) != Some(0)
            {
                return status::INVALID_STATE;
            }
        } else {
            self.pramin_zero(address, u64::from(bytes));
            self.flush_bus();
        }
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
        if self.arch_mode.is_legacy_8b_runlist() && !self.arch_mode.is_pascal() {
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
        if self.has_gp107_graphics() {
            let Some(cur) = self.read_pascal_register(reg as u32) else {
                return status::INVALID_STATE;
            };
            return if self.write_pascal_register(reg, cur | 0x800).is_ok() {
                status::OK
            } else {
                status::INVALID_STATE
            };
        }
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

    fn runlist_wait(&mut self, _gpu: u32, runlist: u32) -> NvStatus {
        if (runlist as usize) >= MAX_RUNLISTS {
            return status::INVALID_ARGUMENT;
        }
        let rl = runlist as usize;
        if !self.runlist_pending[rl][0] && !self.runlist_pending[rl][1] {
            return status::OK;
        }
        let eng_rl_reg = 0x2284u64 + 8 * u64::from(runlist);
        let cleared = runlist_wait_loop(
            || self.rd32(eng_rl_reg),
            || unsafe { nv_rs_os_busy_us(1) },
        );
        if cleared {
            self.runlist_pending[rl] = [false; 2];
            status::OK
        } else {
            NvStatus(0x65)
        }
    }

    fn runlist_begin(&mut self, gpu: u32, runlist: u32) -> NvStatus {
        if (runlist as usize) >= MAX_RUNLISTS {
            return status::INVALID_ARGUMENT;
        }
        let rl = runlist as usize;
        if self.runlist_pending[rl][0] || self.runlist_pending[rl][1] {
            let eng_rl_reg = 0x2284u64 + 8 * u64::from(runlist);
            let v = self.rd32(eng_rl_reg);
            if v == u32::MAX || (v & (1 << 20)) != 0 {
                return NvStatus(0x65);
            }
            self.runlist_pending[rl] = [false; 2];
        }
        self.runlist_active = runlist;
        self.runlist_write_pos = 0;
        self.runlist_entries = 0;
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

    fn runlist_prefix_entries(&self, _gpu: u32, _runlist: u32) -> usize {
        self.runlist_entries as usize
    }

    fn runlist_max_entries(&self, _gpu: u32) -> usize {
        if self.arch_mode.is_legacy_8b_runlist() {
            0x2_0000 / 8
        } else {
            0x2_0000 / 16
        }
    }

    fn runlist_group(&mut self, _gpu: u32, header: [u32; 4]) -> NvStatus {
        let entry_bytes = if self.arch_mode.is_legacy_8b_runlist() {
            8u32
        } else {
            16u32
        };
        if self.runlist_write_pos.saturating_add(entry_bytes) > 0x2_0000 {
            return status::INSUFFICIENT_RESOURCES;
        }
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
            let v1 = if self.arch_mode.is_pascal() {
                let Some(words) = legacy_fifo::encode_pascal_runlist_tsg(tsg_id, tsg_len, ts_scale, ts_timeout) else {
                    return status::INVALID_ARGUMENT;
                };
                words
            } else {
                legacy_fifo::encode_runlist_tsg_v1(tsg_id, tsg_len, ts_scale, ts_timeout)
            };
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
        let entry_bytes = if self.arch_mode.is_legacy_8b_runlist() {
            8u32
        } else {
            16u32
        };
        if self.runlist_write_pos.saturating_add(entry_bytes) > 0x2_0000 {
            return status::INSUFFICIENT_RESOURCES;
        }
        let rl = self.runlist_active as usize;
        let buf = self.runlist_bufs[rl][usize::from(self.runlist_flip[rl])];
        let base = buf + u64::from(self.runlist_write_pos);
        if self.arch_mode.is_legacy_8b_runlist() {
            // Maxwell & Pascal (`_nv040406rm`): 8-byte CHID runlist entry.
            // `fifo::single_channel_runlist`: CHID lives in entry[2][11:0].
            let chid = entry[2] & 0x0fff;
            let v1 = if self.arch_mode.is_pascal() {
                let Some(words) = legacy_fifo::encode_pascal_runlist_channel(entry) else {
                    return status::INVALID_ARGUMENT;
                };
                words
            } else {
                legacy_fifo::encode_runlist_channel_v1(chid)
            };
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
            let v = self.rd32(eng_rl_reg);
            if v == u32::MAX {
                break;
            }
            if v & (1 << 20) == 0 {
                cleared = true;
                break;
            }
            unsafe { nv_rs_os_busy_us(1) };
        }
        if cleared {
            self.runlist_pending[rl] = [false; 2];
        } else {
            self.runlist_pending[rl][idx] = true;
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
            if self.arch_mode.is_pascal() {
                let pending = self.rd32(eng_rl_reg);
                unsafe {
                    nv_rs_bringup_note(self.pci, 0x4c47_00de, runlist);
                    nv_rs_bringup_note(self.pci, 0x4c47_00df, pending);
                }
            }
            NvStatus(0x65) // NV_ERR_TIMEOUT
        }
    }

    fn timeslice_fields(&mut self, _gpu: u32, microseconds: u64) -> Result<(u8, u8), NvStatus> {
        let mut timeout = microseconds.max(1);
        let mut scale = 0u8;
        while timeout > 0xff && scale < 15 {
            timeout >>= 1;
            scale += 1;
        }
        Ok((timeout.min(0xff) as u8, scale))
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
        timeout_us: Option<u32>,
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
            // Pascal routes CE by PTOP. A numeric runlist in 1..=5 can
            // belong to a copy engine and must use the hardware preempt.
            // Maxwell (GM107): video is runlists 1..=3; runlist 4 is CE0 and takes the hardware
            // preempt like any other copy engine.
            if !self.arch_mode.is_pascal() && (1..=video_max).contains(&rl_u8) {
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
        let command = 0x0100_0000 | (group & 0xfff);
        if self.has_gp107_graphics() {
            let issued = preempt_issue_guarded(
                timeout_us,
                || self.read_pascal_register(TSG_PREEMPT_REG as u32).unwrap_or(u32::MAX),
                || unsafe { nv_rs_os_busy_us(1) },
                || self.write_pascal_register(TSG_PREEMPT_REG, command).is_ok(),
            );
            if issued != status::OK {
                return issued;
            }
            if !wait {
                return status::OK;
            }
            let result = preempt_wait_loop(
                timeout_us,
                || self.read_pascal_register(TSG_PREEMPT_REG as u32).unwrap_or(u32::MAX),
                || unsafe { nv_rs_os_busy_us(1) },
            );
            if result == status::OK && self.flush_pascal_bar1().is_err() {
                return status::INVALID_STATE;
            }
            return result;
        }
        let issued = preempt_issue_guarded(
            timeout_us,
            || self.rd32(TSG_PREEMPT_REG),
            || unsafe { nv_rs_os_busy_us(1) },
            || {
                self.wr32(TSG_PREEMPT_REG, command);
                true
            },
        );
        if issued != status::OK {
            self.flush_bus();
            return issued;
        }
        if wait {
            let st = preempt_wait_loop(
                timeout_us,
                || self.rd32(TSG_PREEMPT_REG),
                || unsafe { nv_rs_os_busy_us(1) },
            );
            self.flush_bus();
            return st;
        }
        status::OK
    }

    fn gp107_has_gr_main(&self, gpu: u32, group: u32) -> Result<bool, NvStatus> {
        if !self.present(gpu) || !self.has_gp107_graphics() {
            return Err(status::NOT_SUPPORTED);
        }
        Ok(self
            .tsg_gr_ctxs
            .iter()
            .any(|ctx| ctx.active && ctx.group_id == group))
    }

    fn gp100_cilp(&self, gpu: u32) -> bool {
        self.present(gpu) && self.gp100_cilp_on()
    }

    fn gp107_write_compute_preemption(
        &mut self,
        gpu: u32,
        group: u32,
        mode: ComputePreemptMode,
    ) -> NvStatus {
        if !self.present(gpu) || !self.has_gp107_graphics() {
            return status::NOT_SUPPORTED;
        }
        let Some(ctx) = self
            .tsg_gr_ctxs
            .iter()
            .find(|ctx| ctx.active && ctx.group_id == group)
        else {
            return status::INVALID_STATE;
        };
        if !self.gp107_program_main_compute_preemption(ctx.vram, mode) {
            return status::INVALID_STATE;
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
        // 1. Disable & preempt the channel's runlist BEFORE allocating VRAM or modifying
        //    page tables / `NV_RAMIN_ENGINE_WFI_PTR_LO/HI` (0x210/0x214) / `NV_RAMFC_TARGET`
        //    (0xac |= 0x1_0000), so a bus-loss or preemption timeout never leaks `ctx_phys`
        //    or leaves orphaned page-table entries.
        let rl_bit = 1u32 << (runlist & 31);
        let sched = self.rd32(SCHED_DISABLE_REG);
        if sched == u32::MAX {
            return NvStatus(0x65); // NV_ERR_TIMEOUT
        }
        self.wr32(SCHED_DISABLE_REG, sched | rl_bit);
        self.wr32(RUNLIST_PREEMPT_REG, rl_bit);
        let mut preempted = false;
        for _ in 0..50_000 {
            let v = self.rd32(RUNLIST_PREEMPT_REG);
            if v == u32::MAX {
                break;
            }
            if (v & rl_bit) == 0 {
                preempted = true;
                break;
            }
            unsafe { nv_rs_os_busy_us(1) };
        }
        if !preempted {
            let cur_sched = self.rd32(SCHED_DISABLE_REG);
            if cur_sched != u32::MAX {
                self.wr32(SCHED_DISABLE_REG, cur_sched & !rl_bit);
                self.flush_bus();
            }
            return NvStatus(0x65); // NV_ERR_TIMEOUT
        }
        // 2. Allocate 4 KiB zeroed Falcon engine context buffer in VRAM and map into the
        //    channel's VA space (`PDE3` at instance + 0x200).
        let Some(ctx_phys) = self.alloc_vram(0x1000, 0x1000) else {
            let cur_sched = self.rd32(SCHED_DISABLE_REG);
            if cur_sched != u32::MAX {
                self.wr32(SCHED_DISABLE_REG, cur_sched & !rl_bit);
                self.flush_bus();
            }
            return status::NO_MEMORY;
        };
        self.pramin_zero(ctx_phys, 0x1000);
        let pdb_lo = self.pramin_read32(instance.address + 0x200);
        let pdb_hi = self.pramin_read32(instance.address + 0x204);
        let pde3 = u64::from(pdb_lo & !0xfff) | (u64::from(pdb_hi & 0xff) << 32);
        let (wfi_lo, wfi_hi) = if pde3 != 0 && (pdb_lo & 0x3) == 0 {
            let va = 0x7f_fff0_0000u64 + u64::from(channel & 0xfff) * 0x1000;
            if let Ok(pte4k) = self.walk_or_alloc_v2_pte4k_checked(pde3, va) {
                let pte_idx = (va >> 12) & 0x1ff;
                self.pramin_write64(pte4k + pte_idx * 8, ((ctx_phys >> 12) << 8) | 0x01);
                self.flush_bus();
                if self.flush_tlb(pde3) {
                    (((va as u32) & !0xfff) | 0x4, ((va >> 32) as u32) & 0xff)
                } else {
                    self.pramin_write64(pte4k + pte_idx * 8, 0);
                    ((ctx_phys as u32) & !0xfff, ((ctx_phys >> 32) as u32) & 0xff)
                }
            } else {
                ((ctx_phys as u32) & !0xfff, ((ctx_phys >> 32) as u32) & 0xff)
            }
        } else {
            ((ctx_phys as u32) & !0xfff, ((ctx_phys >> 32) as u32) & 0xff)
        };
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
        if let Some(resources) = self.gp107_graphics.as_ref() {
            if self.arch_mode == EngineArchMode::Pascal(ChipId::Gp100) {
                // MAIN per TSG plus the golden global buffers, as bind_channel maps them.
                let globals = resources.global_mappings();
                return Ok(nv_rs_core::rmapi::channel_image::gp100_context_buffers(
                    self.gr_ctx_sizes[0].size,
                    [globals[0].2, globals[1].2, globals[2].2],
                    buffers,
                ));
            }
            return Ok(nv_rs_core::rmapi::channel_image::gp107_context_buffers(
                self.gr_ctx_sizes[0].size,
                buffers,
            ));
        }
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
        let disabled = self.disable(gpu, channel);
        if self.has_gp107_graphics() && disabled != status::OK {
            return disabled;
        }
        let preempted = self.preempt_group(gpu, group, true, None);
        if self.has_gp107_graphics() {
            if preempted != status::OK {
                return preempted;
            }
            for (offset, value) in [(0x210, 4), (0x214, 0)] {
                if !write_pramin_word_verified(
                    instance.address + offset,
                    value,
                    |reg| self.read_pci_checked(reg),
                    |reg, word| self.write_pascal_register(reg, word).is_ok(),
                    || self.flush_pascal_bar1().is_ok(),
                ) {
                    return status::INVALID_STATE;
                }
            }
            return status::OK;
        }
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
        bar1_bytes: u64,
        vram_usable: u64,
        golden: &nv_rs_core::gpu::gr_golden::GoldenRegions<'_>,
        runlists: &dyn RunlistOwner,
    ) {
        if self
            .engines
            .iter()
            .any(|e| e.gpu_id == gpu_id && !e.active && e.has_pascal_userd_bar1())
        {
            return;
        }
        let slot = self
            .engines
            .iter()
            .position(|e| e.active && e.gpu_id == gpu_id)
            .or_else(|| {
                self.engines
                    .iter()
                    .position(|e| !e.active && !e.has_pascal_userd_bar1())
            });
        if let Some(idx) = slot {
            self.engines[idx].activate(
                gpu_id,
                pci,
                main_ctx_size,
                bar1_base,
                bar1_bytes,
                vram_usable,
                golden,
                runlists,
            );
        }
    }

    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    pub fn activate_legacy(
        &mut self,
        gpu_id: u32,
        pci: *mut c_void,
        profile: &'static LegacyChipProfile,
        main_ctx_size: u64,
        vram_bytes: u64,
        vram_probed: bool,
        graphics: Option<&crate::gp107_firmware::Gp107RuntimeResources>,
        golden_image: Option<&[u8]>,
    ) -> Result<(), i32> {
        if self.by_gpu(gpu_id).is_some() {
            return Ok(());
        }
        if self.engines.iter().any(|engine| engine.gpu_id == gpu_id && engine.has_gp107_graphics()) {
            return Err(-16);
        }
        // A failed retirement retains the binding and GPU identity, but no
        // PCI pointer. Retry only on a fresh lease and after a read-only
        // check that the old BAR1 registers have already been restored.
        if let Some(engine) = self
            .engines
            .iter_mut()
            .find(|e| e.gpu_id == gpu_id && e.has_pascal_userd_bar1())
        {
            engine.pci = pci;
            let restored =
                engine.pascal_userd_registers_restored() && engine.flush_pascal_bar1().is_ok();
            engine.pci = core::ptr::null_mut();
            if !restored {
                return Err(-16);
            }
            engine.pascal_userd_bar1 = None;
            engine.gpu_id = 0;
        }
        let engine = self.engines.iter_mut().find(|e| !e.active && !e.has_pascal_userd_bar1() && !e.has_gp107_graphics()).ok_or(-28)?;
        engine.activate_legacy(
            gpu_id,
            pci,
            profile,
            main_ctx_size,
            vram_bytes,
            vram_probed,
            graphics,
            golden_image,
        )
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
    pub fn deactivate_gpu(&mut self, gpu_id: u32) -> Result<(), i32> {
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
                eng.deactivate()?;
            }
        }
        Ok(())
    }

    pub(crate) fn legacy_bar1_retained(&self, gpu_id: u32) -> bool {
        self.engines.iter().any(|engine| {
            engine.gpu_id == gpu_id && engine.has_pascal_userd_bar1()
        })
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
                let topo =
                    nvl::select_gv100_pce2lce_topology(fused_off, 0, max_links, num_peers as u32);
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
                let _ = eng.flush_tlb(pdb_phys);
            }
        } else {
            for eng in self.engines.iter_mut() {
                if eng.active {
                    let _ = eng.flush_tlb(pdb_phys);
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

    fn uses_gp107_ramfc(&self, gpu: u32) -> bool {
        self.by_gpu(gpu).is_some_and(|engine| engine.uses_gp107_ramfc(gpu))
    }

    fn uses_pascal_runtime_ramfc(&self, gpu: u32) -> bool {
        self.by_gpu(gpu).is_some_and(|engine| engine.uses_pascal_runtime_ramfc(gpu))
    }

    fn gp107_has_gr_main(&self, gpu: u32, group: u32) -> Result<bool, NvStatus> {
        self.by_gpu(gpu)
            .ok_or(status::NOT_SUPPORTED)?
            .gp107_has_gr_main(gpu, group)
    }

    fn gp100_cilp(&self, gpu: u32) -> bool {
        self.by_gpu(gpu).is_some_and(|engine| engine.gp100_cilp(gpu))
    }

    fn gp107_write_compute_preemption(
        &mut self,
        gpu: u32,
        group: u32,
        mode: ComputePreemptMode,
    ) -> NvStatus {
        self.by_gpu_mut(gpu)
            .map_or(status::INVALID_STATE, |engine| {
                engine.gp107_write_compute_preemption(gpu, group, mode)
            })
    }

    fn gp107_cuda_boost(
        &mut self, gpu: u32, client: u32, handle: u32, flags: u32, duration: u32, destroy: bool,
    ) -> NvStatus {
        self.by_gpu_mut(gpu).map_or(NvStatus::NOT_SUPPORTED, |engine| {
            engine.gp107_cuda_boost(gpu, client, handle, flags, duration, destroy)
        })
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

    fn method_buffers_release(
        &mut self,
        gpu: u32,
        group: u32,
        buffers: [u64; RUNQUEUES],
        reusable: bool,
        epoch: u32,
    ) {
        if let Some(e) = self.by_gpu_mut(gpu) {
            e.method_buffers_release(gpu, group, buffers, reusable, epoch);
        }
    }

    fn arena_epoch(&self, gpu: u32) -> u32 {
        self.by_gpu(gpu).map_or(0, |e| e.arena_epoch(gpu))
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

    fn instance_release(
        &mut self,
        gpu: u32,
        channel: u32,
        instance: Instance,
        reusable: bool,
        epoch: u32,
    ) {
        if let Some(e) = self.by_gpu_mut(gpu) {
            e.instance_release(gpu, channel, instance, reusable, epoch);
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

    fn userd_block_available(&self, gpu: u32, block: u32, owner: u64) -> bool {
        self.by_gpu(gpu).is_none_or(|engine| {
            !engine.has_pascal_userd_bar1()
                || unsafe { nv_rs_rmapi_userd_block_available(gpu, block, owner) }
        })
    }

    fn pascal_userd_slot(&self, gpu: u32, channel: u32) -> Result<Option<(u64, u64)>, NvStatus> {
        self.by_gpu(gpu)
            .ok_or(status::NOT_SUPPORTED)?
            .pascal_userd_slot(gpu, channel)
    }

    fn clear_pascal_userd_block(&mut self, gpu: u32, userd: u64) -> NvStatus {
        self.by_gpu_mut(gpu)
            .map_or(status::INVALID_STATE, |engine| {
                engine.clear_pascal_userd_block(gpu, userd)
            })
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

    fn runlist_wait(&mut self, gpu: u32, runlist: u32) -> NvStatus {
        match self.by_gpu_mut(gpu) {
            Some(e) => e.runlist_wait(gpu, runlist),
            None => status::INVALID_STATE,
        }
    }

    fn runlist_prefix_entries(&self, gpu: u32, runlist: u32) -> usize {
        self.by_gpu(gpu)
            .map_or(0, |e| e.runlist_prefix_entries(gpu, runlist))
    }

    fn runlist_max_entries(&self, gpu: u32) -> usize {
        self.by_gpu(gpu)
            .map_or(0x2_0000 / 16, |e| e.runlist_max_entries(gpu))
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
        #[cfg(not(nv_rs_edu_guest))]
        match crate::gsp_route::zero_video(gpu, offset, bytes) {
            Some(true) => return status::OK,
            Some(false) => return NvStatus(0x65), // NV_ERR_TIMEOUT
            None => {}
        }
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

    fn unmap_default_vram(&mut self, gpu: u32, va: u64, size: u64) {
        if let Some(e) = self.by_gpu_mut(gpu) {
            e.unmap_default_vram(gpu, va, size);
        }
    }

    fn unmap_default_vram_checked(
        &mut self,
        gpu: u32,
        va: u64,
        size: u64,
        restore_sparse: bool,
    ) -> NvStatus {
        if size == 0 {
            return status::OK;
        }
        if let Some(e) = self.by_gpu_mut(gpu) {
            return e.unmap_default_vram_checked(gpu, va, size, restore_sparse);
        }
        #[cfg(not(nv_rs_edu_guest))]
        {
            if crate::gsp_route::take_pre_unmapped_dma(gpu, 0, 0, va, size) {
                return status::OK;
            }
            if let Some(st) =
                crate::gsp_route::ga10x_unmap_default_root(gpu, va, size, restore_sparse)
            {
                return st;
            }
        }
        // Fail closed when no live engine slot retired these PTEs.
        status::NOT_SUPPORTED
    }

    fn defers_dma_map_commit(&self, gpu: u32) -> bool {
        if self.by_gpu(gpu).is_some() {
            return false;
        }
        #[cfg(not(nv_rs_edu_guest))]
        {
            crate::gsp_route::ga10x_gpu(gpu)
        }
        #[cfg(nv_rs_edu_guest)]
        {
            false
        }
    }

    fn unmap_space(&mut self, gpu: u32, pdb_phys: u64, va: u64, size: u64) -> NvStatus {
        self.unmap_space_checked(gpu, pdb_phys, 0, va, size, false)
    }

    fn unmap_space_checked(
        &mut self,
        gpu: u32,
        pdb_phys: u64,
        space_id: u64,
        va: u64,
        size: u64,
        restore_sparse: bool,
    ) -> NvStatus {
        if size == 0 {
            return status::OK;
        }
        if let Some(e) = self.by_gpu_mut(gpu) {
            return e.unmap_space(gpu, pdb_phys, va, size);
        }
        #[cfg(not(nv_rs_edu_guest))]
        {
            if crate::gsp_route::take_pre_unmapped_dma(gpu, pdb_phys, space_id, va, size) {
                return status::OK;
            }
            if let Some(st) = crate::gsp_route::ga10x_unmap_root(
                gpu,
                pdb_phys,
                space_id,
                va,
                size,
                restore_sparse,
            ) {
                return st;
            }
        }
        status::NOT_SUPPORTED
    }

    #[allow(clippy::too_many_arguments)]
    fn map_space_sysmem_with_flags(
        &mut self,
        gpu: u32,
        pdb_phys: u64,
        va: u64,
        os_token: u64,
        start_page: u64,
        page_count: u64,
        pte_kind: u8,
        read_only: bool,
        volatile: bool,
        restore_sparse: bool,
    ) -> NvStatus {
        match self.by_gpu_mut(gpu) {
            Some(e) => e.map_space_sysmem_with_flags(
                gpu,
                pdb_phys,
                va,
                os_token,
                start_page,
                page_count,
                pte_kind,
                read_only,
                volatile,
                restore_sparse,
            ),
            None => {
                #[cfg(not(nv_rs_edu_guest))]
                let gsp_pdb_ok =
                    pdb_phys == 0 || crate::gsp_route::ga10x_has_vas_root(gpu, pdb_phys);
                #[cfg(nv_rs_edu_guest)]
                let gsp_pdb_ok = pdb_phys == 0;
                if !gsp_pdb_ok || !matches!(pte_kind, 0 | 0x06) {
                    return status::NOT_SUPPORTED;
                }
                status::OK
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn map_space_vram_with_flags(
        &mut self,
        gpu: u32,
        pdb_phys: u64,
        va: u64,
        vram_phys: u64,
        size: u64,
        pte_kind: u8,
        read_only: bool,
        volatile: bool,
        restore_sparse: bool,
    ) -> NvStatus {
        match self.by_gpu_mut(gpu) {
            Some(e) => e.map_space_vram_with_flags(
                gpu,
                pdb_phys,
                va,
                vram_phys,
                size,
                pte_kind,
                read_only,
                volatile,
                restore_sparse,
            ),
            None => {
                #[cfg(not(nv_rs_edu_guest))]
                let gsp_pdb_ok =
                    pdb_phys == 0 || crate::gsp_route::ga10x_has_vas_root(gpu, pdb_phys);
                #[cfg(nv_rs_edu_guest)]
                let gsp_pdb_ok = pdb_phys == 0;
                if !gsp_pdb_ok {
                    return status::NOT_SUPPORTED;
                }
                status::OK
            }
        }
    }

    fn clear_last_map_unconfirmed(&mut self, gpu: u32) {
        if let Some(e) = self.by_gpu_mut(gpu) {
            e.clear_last_map_unconfirmed(gpu);
        }
    }

    fn take_last_map_unconfirmed(&mut self, gpu: u32) -> bool {
        self.by_gpu_mut(gpu)
            .is_some_and(|e| e.take_last_map_unconfirmed(gpu))
    }

    fn take_last_map_touched_ptes(&mut self, gpu: u32) -> bool {
        self.by_gpu_mut(gpu)
            .is_some_and(|e| e.take_last_map_touched_ptes(gpu))
    }

    fn last_map_unconfirmed(&self) -> bool {
        self.engines
            .iter()
            .any(|e| e.active && e.last_map_unconfirmed())
    }

    fn address_space_active(&self, gpu: u32) -> bool {
        if self.by_gpu(gpu).is_some() {
            return true;
        }
        #[cfg(not(nv_rs_edu_guest))]
        if crate::gsp_route::ga10x_gpu(gpu) {
            return true;
        }
        false
    }

    fn space_active(&self, gpu: u32, pdb_phys: u64, space_id: u64) -> bool {
        if self.by_gpu(gpu).is_some() {
            return true;
        }
        #[cfg(not(nv_rs_edu_guest))]
        {
            return crate::gsp_route::ga10x_space_active(gpu, pdb_phys, space_id);
        }
        #[cfg(nv_rs_edu_guest)]
        {
            let _ = (pdb_phys, space_id);
            false
        }
    }

    fn space_retired(&self, gpu: u32, pdb_phys: u64, space_id: u64) -> bool {
        #[cfg(not(nv_rs_edu_guest))]
        {
            crate::gsp_route::ga10x_space_retired(gpu, pdb_phys, space_id)
        }
        #[cfg(nv_rs_edu_guest)]
        {
            let _ = (gpu, pdb_phys, space_id);
            false
        }
    }
}

/// Encodes a GV100 MMU v2 4 KiB coherent sysmem PTE (`NV_MMU_VER2_PTE_*`) with `read_only`
/// (bit 6) and `volatile` (bit 3) attributes.
pub(crate) const fn default_space_sysmem_pte(phys: u64, read_only: bool, volatile: bool) -> u64 {
    nv_rs_core::mmu::v2_map::encode_v2_pte(phys, 2, 0, read_only, volatile)
}

/// Encodes a GV100 MMU v2 4 KiB VRAM PTE (`NV_MMU_VER2_PTE_*`) with `pte_kind` (bits 63:56),
/// `read_only` (bit 6), and `volatile` (bit 3) attributes.
pub(crate) const fn default_space_vram_pte(
    phys: u64,
    pte_kind: u8,
    read_only: bool,
    volatile: bool,
) -> u64 {
    nv_rs_core::mmu::v2_map::encode_v2_pte(phys, 0, pte_kind, read_only, volatile)
}

#[cfg(test)]
mod tests {
    use super::*;
    use core::cell::Cell;

    #[test]
    fn gp107_pramin_verifies_zero_and_rejects_failed_transactions() {
        let saved_window = 2;
        let selected_window = 1;
        let address = 0x1_0084;
        let aperture = PRAMIN_BASE + 0x84;

        for failure in 0..=10 {
            let step = Cell::new(0);
            let window = Cell::new(saved_window);
            let data = Cell::new(2u32);
            let data_writes = Cell::new(0);
            let restore_attempts = Cell::new(0);
            let advance = || {
                let next = step.get() + 1;
                step.set(next);
                next
            };
            let verified = write_pramin_word_verified(
                address,
                0,
                |reg| {
                    if advance() == failure {
                        return None;
                    }
                    match reg {
                        PRAMIN_WIN_REG => Some(window.get()),
                        _ if reg == aperture => Some(data.get()),
                        _ => panic!("unexpected read"),
                    }
                },
                |reg, value| {
                    if reg == PRAMIN_WIN_REG && value == saved_window {
                        restore_attempts.set(restore_attempts.get() + 1);
                    }
                    if advance() == failure {
                        return false;
                    }
                    match reg {
                        // Also model a posted selection write that reports success
                        // but leaves the saved window selected.
                        PRAMIN_WIN_REG if value == selected_window && failure == 10 => {}
                        PRAMIN_WIN_REG => window.set(value),
                        _ if reg == aperture => {
                            assert_eq!(window.get(), selected_window);
                            data_writes.set(data_writes.get() + 1);
                            data.set(value);
                        }
                        _ => panic!("unexpected write"),
                    }
                    true
                },
                || advance() != failure,
            );
            assert_eq!(verified, failure == 0, "failed access {failure}");
            assert_eq!(restore_attempts.get(), u32::from(failure != 1));
            if matches!(failure, 0 | 5..=9) {
                assert_eq!(data.get(), 0);
            } else {
                assert_eq!(data_writes.get(), 0);
            }
        }
    }

    #[test]
    fn preempt_wait_honors_manual_timeout_budget_and_default() {
        let mut sleeps = 0u32;
        let st_5ms = preempt_wait_loop(Some(5_000), || 1 << 20, || sleeps += 1);
        assert_eq!(st_5ms, NvStatus(0x65));
        assert_eq!(sleeps, 5_000);

        let mut zero_sleeps = 0u32;
        let st_0 = preempt_wait_loop(Some(0), || 1 << 20, || zero_sleeps += 1);
        assert_eq!(st_0, NvStatus(0x65));
        assert_eq!(zero_sleeps, 0);

        let ok_sleeps = Cell::new(0u32);
        let st_ok = preempt_wait_loop(
            Some(5_000),
            || if ok_sleeps.get() >= 3 { 0 } else { 1 << 20 },
            || ok_sleeps.set(ok_sleeps.get() + 1),
        );
        assert_eq!(st_ok, status::OK);
        assert_eq!(ok_sleeps.get(), 3);

        let mut def_sleeps = 0u32;
        let st_def = preempt_wait_loop(None, || 1 << 20, || def_sleeps += 1);
        assert_eq!(st_def, NvStatus(0x65));
        assert_eq!(def_sleeps, 50_000);
    }

    #[test]
    fn preempt_issue_guarded_never_overlaps_a_pending_preempt() {
        // Nothing pending: one read, one write, no wait (as before the guard).
        let reads = Cell::new(0u32);
        let writes = Cell::new(0u32);
        let mut sleeps = 0u32;
        let st = preempt_issue_guarded(
            None,
            || {
                reads.set(reads.get() + 1);
                0
            },
            || sleeps += 1,
            || {
                writes.set(writes.get() + 1);
                true
            },
        );
        assert_eq!(st, status::OK);
        assert_eq!((reads.get(), writes.get(), sleeps), (1, 1, 0));

        // An earlier preempt that clears: the write comes after the wait.
        let waited = Cell::new(0u32);
        let writes = Cell::new(0u32);
        let st = preempt_issue_guarded(
            Some(5_000),
            || if waited.get() >= 3 { 0 } else { 1 << 20 },
            || waited.set(waited.get() + 1),
            || {
                assert_eq!(waited.get(), 3);
                writes.set(writes.get() + 1);
                true
            },
        );
        assert_eq!(st, status::OK);
        assert_eq!(writes.get(), 1);

        // One that never clears: no write, 0x65 after the normal budget.
        let mut stuck_sleeps = 0u32;
        let writes = Cell::new(0u32);
        let st = preempt_issue_guarded(
            Some(5_000),
            || 0x0100_0000 | (1 << 20),
            || stuck_sleeps += 1,
            || {
                writes.set(writes.get() + 1);
                true
            },
        );
        assert_eq!(st, NvStatus(0x65));
        assert_eq!(writes.get(), 0);
        assert_eq!(stuck_sleeps, 5_000);

        // Default budget, and a pending one that reads all-ones mid-wait: no write.
        let mut def_sleeps = 0u32;
        let st = preempt_issue_guarded(None, || 1 << 20, || def_sleeps += 1, || panic!("write"));
        assert_eq!(st, NvStatus(0x65));
        assert_eq!(def_sleeps, 50_000);
        let lost = Cell::new(false);
        let st = preempt_issue_guarded(
            None,
            || if lost.replace(true) { u32::MAX } else { 1 << 20 },
            || {},
            || panic!("write"),
        );
        assert_eq!(st, NvStatus(0x65));

        // An all-ones first read is not taken as pending; a failed write is INVALID_STATE.
        let writes = Cell::new(0u32);
        let st = preempt_issue_guarded(
            None,
            || u32::MAX,
            || panic!("wait"),
            || {
                writes.set(writes.get() + 1);
                false
            },
        );
        assert_eq!(st, status::INVALID_STATE);
        assert_eq!(writes.get(), 1);
    }

    #[test]
    fn runlist_wait_loop_clears_or_times_out() {
        let sleeps = Cell::new(0u32);
        assert!(runlist_wait_loop(
            || if sleeps.get() >= 2 { 0 } else { 1 << 20 },
            || sleeps.set(sleeps.get() + 1),
        ));
        assert_eq!(sleeps.get(), 2);

        let mut timeout_sleeps = 0u32;
        assert!(!runlist_wait_loop(|| 1 << 20, || timeout_sleeps += 1));
        assert_eq!(timeout_sleeps, 50_000);
    }

    #[test]
    fn live_engine_unmap_default_vram_checked_and_sysmem_flags_contracts() {
        let mut eng = LiveEngine::new();
        // Inactive LiveEngine fails closed on nonzero unmap and accepts zero-size unmap.
        assert_eq!(eng.unmap_default_vram_checked(1, 0x1_0000, 0, false), status::OK);
        assert_eq!(
            eng.unmap_default_vram_checked(1, 0x1_0000, 0x1000, false),
            status::INVALID_STATE
        );
        // LiveEngine accepts valid read_only / volatile combinations on default space (reaching
        // `ensure_rm_default_pdb` -> NO_MEMORY when inactive), while still rejecting nonzero
        // sysmem pte_kind or nonzero explicit PDBs with NOT_SUPPORTED.
        assert_eq!(
            eng.map_space_sysmem_with_flags(1, 0, 0x1_0000, 1, 0, 1, 0x06, false, true, false),
            status::NOT_SUPPORTED
        );
        assert_eq!(
            eng.map_space_sysmem_with_flags(1, 0, 0x1_0000, 1, 0, 1, 0x00, true, true, false),
            status::NO_MEMORY
        );
        assert_eq!(
            eng.map_space_sysmem_with_flags(1, 0, 0x1_0000, 1, 0, 1, 0x00, false, false, true),
            status::NO_MEMORY
        );
        assert_eq!(
            eng.map_space_sysmem_with_flags(1, 0x2000, 0x1_0000, 1, 0, 1, 0x00, false, true, false),
            status::NOT_SUPPORTED
        );
        assert_eq!(
            eng.map_space_vram_with_flags(
                1, 0, 0x1_0000, 0x2_0000, 0x1000, 0xfe, true, true, true
            ),
            status::NO_MEMORY
        );
        assert_eq!(
            eng.map_space_vram_with_flags(
                1, 0x2000, 0x1_0000, 0x2_0000, 0x1000, 0xfe, false, false, false
            ),
            status::NOT_SUPPORTED
        );

        // `last_map_unconfirmed` and `last_map_touched_ptes` lifecycle on LiveEngine.
        assert!(!eng.last_map_unconfirmed());
        assert!(!eng.take_last_map_touched_ptes(1));
        eng.last_map_unconfirmed = true;
        eng.last_map_touched_ptes = true;
        assert!(eng.last_map_unconfirmed());
        assert!(eng.take_last_map_unconfirmed(1));
        assert!(!eng.last_map_unconfirmed());
        assert!(eng.take_last_map_touched_ptes(1));
        assert!(!eng.take_last_map_touched_ptes(1));
        eng.last_map_unconfirmed = true;
        eng.last_map_touched_ptes = true;
        eng.clear_last_map_unconfirmed(1);
        assert!(!eng.last_map_unconfirmed());
        assert!(!eng.take_last_map_touched_ptes(1));

        // Verify MMU v2 PTE encoding bits for default-space sysmem & VRAM (`read_only` bit 6,
        // `volatile` bit 3, `APERTURE` bits 2:1, `VALID` bit 0, `KIND` bits 63:56).
        let phys = 0x0012_3450_0000u64;
        let addr_bits = (phys >> 12) << 8;
        assert_eq!(default_space_sysmem_pte(phys, false, false), addr_bits | 0x05);
        assert_eq!(default_space_sysmem_pte(phys, false, true), addr_bits | 0x0d);
        assert_eq!(default_space_sysmem_pte(phys, true, false), addr_bits | 0x45);
        assert_eq!(default_space_sysmem_pte(phys, true, true), addr_bits | 0x4d);
        let kind_bits = 0xfeu64 << 56;
        assert_eq!(
            default_space_vram_pte(phys, 0xfe, false, false),
            kind_bits | addr_bits | 0x01
        );
        assert_eq!(
            default_space_vram_pte(phys, 0xfe, false, true),
            kind_bits | addr_bits | 0x09
        );
        assert_eq!(
            default_space_vram_pte(phys, 0xfe, true, false),
            kind_bits | addr_bits | 0x41
        );
        assert_eq!(
            default_space_vram_pte(phys, 0xfe, true, true),
            kind_bits | addr_bits | 0x49
        );

        // LiveEnginePool allows GA10x default-root generic sysmem (0x06) and VRAM flags when
        // GSP-routed (no LiveEngine entry), while rejecting unrepresentable kinds and unknown
        // nonzero PDBs, returning OK on default-root unmap when no GPU or GSP session exists,
        // and failing closed with NOT_SUPPORTED when retirement on an explicit PDB cannot be
        // confirmed.
        let mut pool = LiveEnginePool::new();
        assert_eq!(
            pool.map_space_sysmem_with_flags(
                0x1060,
                0,
                0x1_2000_0000,
                1,
                0,
                1,
                0x06,
                false,
                true,
                false
            ),
            status::OK
        );
        assert_eq!(
            pool.map_space_sysmem_with_flags(
                0x1060,
                0,
                0x1_2000_0000,
                1,
                0,
                1,
                0x06,
                true,
                false,
                true
            ),
            status::OK
        );
        assert_eq!(
            pool.map_space_sysmem_with_flags(
                0x1060,
                0,
                0x1_2000_0000,
                1,
                0,
                1,
                0x08,
                false,
                true,
                false
            ),
            status::NOT_SUPPORTED
        );
        assert_eq!(
            pool.map_space_sysmem_with_flags(
                0x1060,
                0x2000_0000,
                0x1_2000_0000,
                1,
                0,
                1,
                0x06,
                false,
                true,
                false
            ),
            status::NOT_SUPPORTED
        );
        assert_eq!(
            pool.map_space_vram_with_flags(
                0x1060,
                0,
                0x1_2000_0000,
                0x4000_0000,
                0x1000,
                0x06,
                true,
                true,
                true
            ),
            status::OK
        );
        assert_eq!(
            pool.map_space_vram_with_flags(
                0x1060,
                0x2000_0000,
                0x1_2000_0000,
                0x4000_0000,
                0x1000,
                0x06,
                false,
                false,
                false
            ),
            status::NOT_SUPPORTED
        );
        assert_eq!(
            pool.unmap_default_vram_checked(0x1060, 0x1_2000_0000, 0, false),
            status::OK
        );
        #[cfg(not(nv_rs_edu_guest))]
        assert_eq!(
            pool.unmap_default_vram_checked(0x1060, 0x1_2000_0000, 0x1000, false),
            status::OK
        );
        #[cfg(nv_rs_edu_guest)]
        assert_eq!(
            pool.unmap_default_vram_checked(0x1060, 0x1_2000_0000, 0x1000, false),
            status::NOT_SUPPORTED
        );
        // An explicit non-zero PDB with no live engine or active GSP VAS cannot confirm
        // retirement and must fail closed with NOT_SUPPORTED.
        assert_eq!(
            pool.unmap_space_checked(0x1060, 0x2000_0000, 1, 0x1_2000_0000, 0x1000, false),
            status::NOT_SUPPORTED
        );
    }
}
