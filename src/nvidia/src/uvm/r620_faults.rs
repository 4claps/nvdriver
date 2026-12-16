//! The replayable MMU fault buffer of the R620 GPU (Ada AD102 on GSP-RM 620.70.06), managed plan stage S3
//! (module parameter `uvm_r620_faults`), as pure code: the RM controls the
//! probe sends and their answers, the virtual-function (VF) register offsets stock CPU-RM hands to UVM, a fault
//! packet decoded as stock UVM's Ada HAL decodes it, the ring arithmetic of stock's fetch and flush, and the lookup of a
//! fault's channel in a table of retained channels. Step S3a uses only the probe parts ([`probe`]); the decoder, the
//! ring and the lookup are not called by the driver yet (step S3b).
//!
//! Stock paths: `kernel-open/nvidia-uvm/...` and `src/nvidia/...` of open-gpu-kernel-modules 620.73.04, headers under
//! `src/common/...` of the same tree. Ada inherits its fault-buffer HAL from Turing, and its MMU engine type and uTLB
//! mapping from GA100 (uvm_hal.c:340-372 fault_buffer_table, :238-266 arch_table), so the packet decoder follows
//! `uvm_turing_fault_buffer.c` (compiled against `hwref/turing/tu102/dev_fault.h`) and `uvm_ampere_fault_buffer.c`
//! / `uvm_ampere_mmu.c` (against `hwref/ampere/ga100/dev_fault.h`).
#![forbid(unsafe_code)]

use super::fault_packet::{self, FaultPacket};
use super::replayable_faults::{
    FaultBufferRegMap, GET_GETPTR_CORRUPTED_CLEAR, GET_OVERFLOW_CLEAR, PTR_MASK,
    PUT_GETPTR_CORRUPTED, PUT_OVERFLOW,
};
use crate::le;

// ---- the module parameter ----

/// `uvm_r620_faults` (uvm_node.c): 0 never touches anything of S3, 1 probes, 2 registers the buffer and services it
/// cancel-only (step S3b), 3 services faults inside the owner's managed blocks into system memory and registers the
/// non-replayable shadow buffer (managed plan stage S4a; [`service_mode`] decides whether its prerequisites hold).
/// Any other value is 0.
pub const fn faults_mode(param: u32) -> u32 {
    if param <= 3 {
        param
    } else {
        0
    }
}

/// Why `uvm_r620_faults=3` runs as 2 (cancel-only, no non-replayable buffer): a prerequisite of managed plan stage
/// S4a does not hold at load.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ServiceFallback {
    /// `uvm_managed` is not 1..=4: only the block table of those modes is serviced (mode 0's eager 4 KiB ranges
    /// have no blocks).
    ManagedMode(u32),
    /// `uvm_r620_kchan` is not 2: the managed path's own invalidates would go to the runtime worker under the managed
    /// lock (plan: no GSP-RM RPC or worker request under `managed_sem` or a block mutex).
    KchanMode(u32),
}

/// The mode the R620 fault buffer runs in, from the three module parameters read at load: `uvm_r620_faults` as
/// [`faults_mode`] reads it, except that 3 needs `uvm_managed` 1..=4 (stage S4b's lazy mode 2, stage S5's VRAM
/// residency mode 3, and stage S6's eviction/thrashing mode 4 rely on it: `managed::managed_mode`) and
/// `uvm_r620_kchan=2`, else it runs as 2 and the reason comes back (the kernel side notes it once and counts it: fail
/// safe to the lower mode).
pub const fn service_mode(faults: u32, managed: u32, kchan: u32) -> (u32, Option<ServiceFallback>) {
    let m = faults_mode(faults);
    if m != 3 {
        return (m, None);
    }
    if managed < 1 || managed > 4 {
        return (2, Some(ServiceFallback::ManagedMode(managed)));
    }
    if kchan != 2 {
        return (2, Some(ServiceFallback::KchanMode(kchan)));
    }
    (3, None)
}

// ---- RM controls (ctrl2080internal.h) ----

/// `NV2080_CTRL_CMD_INTERNAL_GMMU_GET_STATIC_INFO` (ctrl2080internal.h:1429), sent by CPU-RM on GSP-RM's internal
/// client and subdevice at `kgmmuStateInitLocked` (`_kgmmuInitStaticInfo`, kern_gmmu.c:165-191), once per GSP boot.
///
/// Not a pure read on the GPU side: its handler, `subdeviceCtrlCmdGmmuGetStaticInfo_IMPL` (kern_gmmu.c:3171-3197),
/// calls `kgmmuSetAndGetDefaultFaultBufferSize_HAL` for the REPLAYABLE and the NON_REPLAYABLE buffer
/// (kern_gmmu.c:3181-3186), and that HAL's AD102 body, `_TU102` (kern_gmmu_tu102.c:548-566; AD102 per
/// g_kern_gmmu_nvoc.c:1363-1373), read-modify-writes `NV_VIRTUAL_FUNCTION_PRIV_MMU_FAULT_BUFFER_SIZE(index)` with
/// `_SET_DEFAULT_YES` (tu102 dev_vm.h:100, 107-109) and reads `_VAL` back. Physical RM makes the same call when it
/// programs a buffer (`kgmmuEnableFaultBuffer`, kern_gmmu_gv100.c:1469). So GSP-RM writes the SIZE register of both
/// buffers, including the non-replayable one it owns and runs. The open tree has only the kernel-RM side of that
/// dispatch; that the closed GSP-RM 620.70.06 build runs the same `_TU102` body is inferred, not seen.
pub const GMMU_GET_STATIC_INFO_CMD: u32 = 0x2080_0a59;
/// `NV2080_CTRL_INTERNAL_GMMU_GET_STATIC_INFO_PARAMS` (ctrl2080internal.h:1433-1438): four `NvU32`.
pub const GMMU_GET_STATIC_INFO_PARAMS: usize = 16;
/// `NV2080_CTRL_CMD_INTERNAL_INTR_GET_KERNEL_TABLE` (ctrl2080internal.h:1480), CPU-RM's source of every interrupt
/// vector (`intrInitInterruptTable_KERNEL`, intr.c:1089-1154).
pub const INTR_GET_KERNEL_TABLE_CMD: u32 = 0x2080_0a5c;
/// `sizeof(NV2080_CTRL_INTERNAL_INTR_GET_KERNEL_TABLE_PARAMS)` of 620 (ctrl2080internal.h:1493-1498, the same lines in
/// the 620.70.06 firmware's tree and in 620.73.04): `tableLen` at 0, `table[128]` of 16 bytes at 4 (ends at 0x804),
/// padding to the 8-aligned `subtreeMap[NV2080_INTR_CATEGORY_ENUM_COUNT = 8]` of `NvU64` at 0x808 (ctrl2080mc.h:340-357),
/// `disabledGinMessage` at 0x848, padding to the struct's 8-byte alignment: 0x850 bytes. Stock sends exactly
/// `sizeof *pParams` (intr.c:1110-1118), and resserv refuses any other `paramsSize` with NV_ERR_INVALID_PARAM_STRUCT
/// (rs_resource.c:134-142; the method's `paramSize` is that sizeof, g_subdevice_nvoc.c:6880-6881).
///
/// Not the 580 size: 580.178.04 has 7 categories and no `disabledGinMessage`, 0x840 (2112) bytes, which is what
/// `crate::rmapi::control_table` (580) and the GA10x 580 boot's `ga10x_events::setup` use.
pub const INTR_GET_KERNEL_TABLE_PARAMS: usize = 0x850;
/// `NV2080_CTRL_INTERNAL_INTR_MAX_TABLE_SIZE` (ctrl2080internal.h:1482).
pub const INTR_MAX_TABLE_SIZE: u32 = 128;
/// `NV2080_CTRL_INTERNAL_INTR_GET_KERNEL_TABLE_ENTRY` (ctrl2080internal.h:1484-1489): `engineIdx` u16 at 0,
/// `pmcIntrMask` at 4, `vectorStall` at 8, `vectorNonStall` at 12.
pub const INTR_TABLE_ENTRY_BYTES: usize = 16;
/// `table` of the parameters, after `tableLen`.
pub const INTR_TABLE_OFFSET: usize = 4;
/// `NV2080_INTR_CATEGORY_UVM_OWNED` (ctrl2080mc.h:346): the subtree category owning replayable faults.
pub const INTR_CATEGORY_UVM_OWNED: usize = 5;
/// `NV2080_INTR_CATEGORY_ENUM_COUNT` (ctrl2080mc.h:349) of 620: the entries of `subtreeMap`.
pub const INTR_CATEGORY_ENUM_COUNT: usize = 8;
/// `subtreeMap` of the parameters: 8-aligned `NV2080_INTR_CATEGORY_SUBTREE_MAP` (one `NvU64`, ctrl2080mc.h:354-357).
pub const INTR_SUBTREE_MAP_OFFSET: usize = 0x808;
/// `disabledGinMessage` of the parameters (ctrl2080internal.h:1497); not read by the probe.
pub const INTR_DISABLED_GIN_MESSAGE_OFFSET: usize = 0x848;
/// `NV2080_CTRL_CMD_INTERNAL_GMMU_REGISTER_FAULT_BUFFER` (ctrl2080internal.h:1831), step S3b.
pub const GMMU_REGISTER_FAULT_BUFFER_CMD: u32 = 0x2080_0a9b;
/// `NV2080_CTRL_INTERNAL_GMMU_REGISTER_FAULT_BUFFER_PARAMS` (ctrl2080internal.h:1836-1841): `hClient`, `hObject`,
/// `faultBufferSize`, then 256 8-aligned `NvU64` page addresses from offset 16: 2064 bytes.
pub const GMMU_REGISTER_FAULT_BUFFER_PARAMS: usize = 2064;
/// `NV2080_CTRL_CMD_INTERNAL_GMMU_UNREGISTER_FAULT_BUFFER` (ctrl2080internal.h:1851), no parameters; step S3b.
pub const GMMU_UNREGISTER_FAULT_BUFFER_CMD: u32 = 0x2080_0a9c;
/// `NV2080_CTRL_INTERNAL_GMMU_FAULT_BUFFER_MAX_PAGES` (ctrl2080internal.h:1833).
pub const FAULT_BUFFER_MAX_PAGES: u32 = 256;
/// `RM_PAGE_SIZE`.
pub const RM_PAGE_SIZE: u32 = 0x1000;
/// `NVC369_BUF_SIZE` (clc369.h): one fault packet.
pub const ENTRY_BYTES: u32 = fault_packet::ENTRY_BYTES as u32;
/// `MC_ENGINE_IDX_GSP` (engine_idx.h:90), the engine raising `SWGEN0` on GSP->CPU status-queue events.
pub const MC_ENGINE_IDX_GSP: u16 = 50;
/// `MC_ENGINE_IDX_REPLAYABLE_FAULT` (engine_idx.h:101), the engine `kgmmuGetFaultRegisterMappings_TU102` asks the
/// interrupt table for (kern_gmmu_tu102.c:206).
pub const MC_ENGINE_IDX_REPLAYABLE_FAULT: u16 = 59;
/// `NV_INTR_VECTOR_INVALID` (dev_ctrl_defines.h:87).
pub const NV_INTR_VECTOR_INVALID: u32 = u32::MAX;

/// Validates an `INTR_GET_KERNEL_TABLE` reply slice and returns its `tableLen`.
fn intr_table_len(p: &[u8]) -> Result<u32, TableError> {
    if p.len() < INTR_GET_KERNEL_TABLE_PARAMS {
        return Err(TableError::Short);
    }
    let len = le::get::u32(p, 0).ok_or(TableError::Short)?;
    if len > INTR_MAX_TABLE_SIZE {
        return Err(TableError::OutOfRange(len));
    }
    Ok(len)
}

/// GSP-RM's answer to [`GMMU_GET_STATIC_INFO_CMD`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GmmuStaticInfo {
    /// `replayableFaultBufferSize`: the default size of the replayable buffer, bytes (the size CPU-RM allocates and
    /// registers, kern_gmmu.c:1244 and 1281).
    pub replayable_size: u32,
    pub replayable_shadow_metadata_size: u32,
    pub non_replayable_size: u32,
    pub non_replayable_shadow_metadata_size: u32,
}

/// Why a replayable buffer size cannot be registered.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Unfit {
    /// 0 bytes.
    Empty,
    /// Not a whole number of fault packets (stock UVM asserts it, uvm_gpu_replayable_faults.c:146-147).
    NotEntryMultiple,
    /// More pages than the REGISTER parameters hold: CPU-RM refuses with NV_ERR_BUFFER_TOO_SMALL before the RPC
    /// (kern_gmmu.c:1267-1273).
    TooManyPages(u32),
}

/// The replayable buffer as registered: its size, its 4 KiB pages and its fault packets.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Geometry {
    pub size: u32,
    /// `RM_PAGE_ALIGN_UP(faultBufferSize) / RM_PAGE_SIZE` (kern_gmmu.c:1267).
    pub pages: u32,
    /// `max_faults = bufferSize / entry_size` (uvm_gpu_replayable_faults.c:149-150).
    pub max_faults: u32,
}

impl GmmuStaticInfo {
    /// The parameters as GSP-RM returned them; `None` when fewer than 16 bytes came back.
    pub fn decode(p: &[u8]) -> Option<Self> {
        Some(Self {
            replayable_size: le::get::u32(p, 0)?,
            replayable_shadow_metadata_size: le::get::u32(p, 4)?,
            non_replayable_size: le::get::u32(p, 8)?,
            non_replayable_shadow_metadata_size: le::get::u32(p, 12)?,
        })
    }

    /// `numBufferPages` of `kgmmuFaultBufferReplayableAllocate_IMPL` (kern_gmmu.c:1267), without C's wrap past 4 GiB.
    pub const fn replayable_pages(&self) -> u32 {
        let pages = (self.replayable_size as u64).div_ceil(RM_PAGE_SIZE as u64);
        if pages > u32::MAX as u64 {
            u32::MAX
        } else {
            pages as u32
        }
    }

    /// The replayable buffer CPU-RM would allocate and register (kern_gmmu.c:1244-1295), or why it would not.
    pub const fn replayable(&self) -> Result<Geometry, Unfit> {
        let size = self.replayable_size;
        if size == 0 {
            return Err(Unfit::Empty);
        }
        if !size.is_multiple_of(ENTRY_BYTES) {
            return Err(Unfit::NotEntryMultiple);
        }
        let pages = self.replayable_pages();
        if pages > FAULT_BUFFER_MAX_PAGES {
            return Err(Unfit::TooManyPages(pages));
        }
        Ok(Geometry {
            size,
            pages,
            max_faults: size / ENTRY_BYTES,
        })
    }
}

/// One entry of the kernel interrupt table.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct IntrEntry {
    pub engine_idx: u16,
    pub pmc_intr_mask: u32,
    pub vector_stall: u32,
    pub vector_non_stall: u32,
}

/// A kernel interrupt table CPU-RM would not take.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TableError {
    /// `tableLen` above 128: NV_ERR_OUT_OF_RANGE (intr.c:1119-1123).
    OutOfRange(u32),
    /// Fewer bytes than the parameters.
    Short,
}

/// `intrGetInterruptTableEntryFromEngineId_IMPL` (intr.c:574-607) over the table `intrInitInterruptTable_KERNEL`
/// copies (intr.c:1119-1141): the first of the `tableLen` entries naming `engine`, `None` when none does.
pub fn intr_table_entry(p: &[u8], engine: u16) -> Result<Option<IntrEntry>, TableError> {
    let len = intr_table_len(p)?;
    for i in 0..len as usize {
        let at = INTR_TABLE_OFFSET + INTR_TABLE_ENTRY_BYTES * i;
        let idx = le::get::u16(p, at).ok_or(TableError::Short)?;
        if idx != engine {
            continue;
        }
        return Ok(Some(IntrEntry {
            engine_idx: idx,
            pmc_intr_mask: le::get::u32(p, at + 4).ok_or(TableError::Short)?,
            vector_stall: le::get::u32(p, at + 8).ok_or(TableError::Short)?,
            vector_non_stall: le::get::u32(p, at + 12).ok_or(TableError::Short)?,
        }));
    }
    Ok(None)
}

/// Decodes `subtreeMap[category].subtreeMask` from an `INTR_GET_KERNEL_TABLE` 620 reply
/// (`ctrl2080internal.h:1496`, `ctrl2080mc.h:340-357`).
pub fn intr_subtree_mask(p: &[u8], category: usize) -> Result<u64, TableError> {
    if category >= INTR_CATEGORY_ENUM_COUNT {
        return Err(TableError::Short);
    }
    let _ = intr_table_len(p)?;
    le::get::u64(p, INTR_SUBTREE_MAP_OFFSET + 8 * category).ok_or(TableError::Short)
}

/// Decodes all 8 `subtreeMap[0..8]` masks from an `INTR_GET_KERNEL_TABLE` 620 reply.
pub fn intr_subtree_maps(p: &[u8]) -> Result<[u64; INTR_CATEGORY_ENUM_COUNT], TableError> {
    let _ = intr_table_len(p)?;
    let mut out = [0u64; INTR_CATEGORY_ENUM_COUNT];
    for (i, slot) in out.iter_mut().enumerate() {
        *slot = le::get::u64(p, INTR_SUBTREE_MAP_OFFSET + 8 * i).ok_or(TableError::Short)?;
    }
    Ok(out)
}

// ---- the VF registers (tu102 dev_vm.h:24-113; ga102 dev_vm.h:49-50) ----

/// `DRF_BASE(NV_VIRTUAL_FUNCTION_FULL_PHYS_OFFSET)` (tu102 dev_vm.h:28): `gpuGetVirtRegPhysOffset_TU102`
/// (kern_gpu_tu102.c:99-106), AD102's too (g_gpu_nvoc.c:1600-1608); `GPU_GET_VREG_OFFSET` adds it
/// (g_gpu_access_nvoc.h:276).
pub const VF_BASE: u32 = 0x00b8_0000;
/// `NV_VIRTUAL_FUNCTION_PRIV_MMU_REPLAY_FAULT_BUFFER` (tu102 dev_vm.h:73).
pub const REPLAY_FAULT_BUFFER: u32 = super::replayable_faults::FAULT_BUFFER_REPLAYABLE_INDEX;
/// Turing/Ampere/Ada/Hopper VF register map derived directly from [`FaultBufferRegMap::gh100`].
const VF_REPLAY_REGS: FaultBufferRegMap =
    match FaultBufferRegMap::gh100(REPLAY_FAULT_BUFFER, VF_BASE, 0) {
        Ok(m) => m,
        Err(_) => unreachable!(),
    };
/// `NV_VIRTUAL_FUNCTION_PRIV_MMU_FAULT_BUFFER_GET(1)` (tu102 dev_vm.h:78, `0x3008 + i * 32`).
pub const VF_FAULT_BUFFER_GET: u32 = VF_REPLAY_REGS.get;
/// `NV_VIRTUAL_FUNCTION_PRIV_MMU_FAULT_BUFFER_PUT(1)` (tu102 dev_vm.h:90, `0x300C + i * 32`).
pub const VF_FAULT_BUFFER_PUT: u32 = VF_REPLAY_REGS.put;
/// `NV_VIRTUAL_FUNCTION_PRIV_MMU_PAGE_FAULT_CTRL` (tu102 dev_vm.h:113), UVM's `pPrefetchCtrl` for the replayable
/// buffer (kern_gmmu_tu102.c:224-229); its PRF_FILTER field is `NV_PFB_PRI_MMU_PAGE_FAULT_CTRL_PRF_FILTER` 1:0,
/// SEND_ALL 0, SEND_NONE 3 (hwref/turing/tu102/dev_fb.h:34-37, uvm_turing_mmu.c:375-412).
pub const VF_PAGE_FAULT_CTRL: u32 = VF_REPLAY_REGS.fault_status;
/// `NV_VIRTUAL_FUNCTION_PRIV_CPU_INTR_LEAF(i)` (tu102 dev_vm.h:54, ga102 dev_vm.h:49): `0x1000 + i * 4`.
pub const VF_CPU_INTR_LEAF: u32 = VF_REPLAY_REGS.intr_status;
/// `NV_VIRTUAL_FUNCTION_PRIV_CPU_INTR_LEAF_EN_SET(i)` (tu102 dev_vm.h:58): `0x1200 + i * 4`.
pub const VF_CPU_INTR_LEAF_EN_SET: u32 = VF_REPLAY_REGS.intr_en_set;
/// `NV_VIRTUAL_FUNCTION_PRIV_CPU_INTR_LEAF_EN_CLEAR(i)` (tu102 dev_vm.h:62): `0x1400 + i * 4`.
pub const VF_CPU_INTR_LEAF_EN_CLEAR: u32 = VF_REPLAY_REGS.intr_en_clear;
/// `NV_VIRTUAL_FUNCTION_PRIV_CPU_INTR_TOP(0)` (ga102 dev_vm.h:26-32): `0x1600`.
pub const VF_CPU_INTR_TOP: u32 = VF_BASE + 0x1600;
/// `NV_VIRTUAL_FUNCTION_PRIV_CPU_INTR_TOP_EN_SET(0)` (ga102 dev_vm.h:33-40): `0x1608`.
pub const VF_CPU_INTR_TOP_EN_SET: u32 = VF_BASE + 0x1608;
/// `NV_VIRTUAL_FUNCTION_PRIV_CPU_INTR_TOP_EN_CLEAR(0)` (ga102 dev_vm.h:41-48): `0x1610`.
pub const VF_CPU_INTR_TOP_EN_CLEAR: u32 = VF_BASE + 0x1610;
/// `DEVICE_BASE(NV_PCFG) + NV_XVE_CYA_2` (ad102/dev_nv_pcfg_xve_regmap.h:27, gm107/dev_nv_xve.h:163,
/// kernel_bif_gm107.c:134-149): write 0 in top-half to re-arm single MSI on TU102..AD107.
pub const PCFG_XVE_CYA_2: u32 = 0x0008_8704;
/// `NV_VIRTUAL_FUNCTION_PRIV_CPU_INTR_LEAF__SIZE_1` (ga102 dev_vm.h:50; tu102 dev_vm.h:55): 8 leaf registers.
pub const CPU_INTR_LEAVES: u32 = 8;
/// `NV_PFB_PRI_MMU_PAGE_FAULT_CTRL_PRF_FILTER` (hwref/turing/tu102/dev_fb.h:35-37).
pub const PRF_FILTER_MASK: u32 = 0x3;
pub const PRF_FILTER_SEND_ALL: u32 = 0;
pub const PRF_FILTER_SEND_NONE: u32 = 3;

/// The replayable buffer's interrupt bit: `NV_CTRL_INTR_GPU_VECTOR_TO_LEAF_REG` / `_LEAF_BIT` of the vector
/// (dev_ctrl_defines.h:70-71) as `kgmmuGetFaultRegisterMappings_TU102` computes them (kern_gmmu_tu102.c:206-210,
/// `faultMask = NVBIT(leafBit)` :227).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LeafBit {
    pub vector: u32,
    pub leaf: u32,
    pub bit: u32,
}

impl LeafBit {
    /// `None` for the invalid vector and for a vector past the VF's 8 leaf registers (stock would compute an address
    /// outside them; this driver reads nothing then).
    pub const fn of(vector: u32) -> Option<Self> {
        if vector == NV_INTR_VECTOR_INVALID || vector / 32 >= CPU_INTR_LEAVES {
            return None;
        }
        Some(Self {
            vector,
            leaf: vector / 32,
            bit: vector % 32,
        })
    }

    /// `replayableFaultMask` (`NVBIT(leafBit)`).
    pub const fn mask(&self) -> u32 {
        match 1u32.checked_shl(self.bit) {
            Some(m) => m,
            None => 0,
        }
    }

    /// `pPmcIntr`: `NV_VIRTUAL_FUNCTION_PRIV_CPU_INTR_LEAF(leafReg)` (kern_gmmu_tu102.c:222).
    pub const fn leaf_reg(&self) -> u32 {
        VF_CPU_INTR_LEAF + 4 * self.leaf
    }

    /// `pPmcIntrEnSet` (kern_gmmu_tu102.c:221).
    pub const fn leaf_en_set_reg(&self) -> u32 {
        VF_CPU_INTR_LEAF_EN_SET + 4 * self.leaf
    }

    /// `pPmcIntrEnClear` (kern_gmmu_tu102.c:222).
    pub const fn leaf_en_clear_reg(&self) -> u32 {
        VF_CPU_INTR_LEAF_EN_CLEAR + 4 * self.leaf
    }

    /// The top-level subtree owning this leaf (`NV_CTRL_INTR_LEAF_IDX_TO_SUBTREE`, dev_ctrl_defines.h:77-78:
    /// `leaf / 2`, e.g. leaf 2 -> subtree 1 = `NV_CPU_INTR_UVM_SUBTREE_START`).
    pub const fn subtree(&self) -> u32 {
        self.leaf / 2
    }

    /// The `CPU_INTR_TOP(0)` / `TOP_EN_*` bit for this leaf's subtree (`1 << subtree()`).
    pub const fn top_bit(&self) -> u32 {
        match 1u32.checked_shl(self.subtree()) {
            Some(b) => b,
            None => 0,
        }
    }

    /// Whether this leaf's subtree is present in a `subtreeMap[category].subtreeMask` bitmask.
    pub const fn in_subtree_mask(&self, mask: u64) -> bool {
        match 1u64.checked_shl(self.subtree()) {
            Some(b) => (mask & b) != 0,
            None => false,
        }
    }
}

// ---- the S3a probe ----

/// What the probe asks of the driver: an RM control on GSP-RM's internal client and subdevice, and a lock-free BAR0
/// read (the plan's U5: the poller of S3b will read GET and PUT with no RM lock, as stock UVM reads them through its
/// BAR0 mapping).
pub trait ProbeIo {
    /// `pRmApi->Control(pRmApi, hInternalClient, hInternalSubdevice, cmd, params, len)`: the RM status (the
    /// parameters hold the answer when it is 0), or an errno when nothing came back.
    fn internal_control(&mut self, cmd: u32, params: &mut [u8]) -> Result<u32, i32>;
    /// One 32-bit BAR0 read; `None` when the access was refused.
    fn read32(&mut self, offset: u32) -> Option<u32>;
}

/// One control's outcome.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Answer<T> {
    /// RM status 0 and the decoded parameters.
    Ok(T),
    /// A non-zero RM status.
    Status(u32),
    /// No answer (an errno of the transport).
    Errno(i32),
    /// Status 0 but parameters this code does not accept.
    Malformed,
}

/// The replayable buffer's registers as the probe read them (raw values; `None`: the read was refused or not requested).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RegSnapshot {
    pub get: Option<u32>,
    pub put: Option<u32>,
    pub page_fault_ctrl: Option<u32>,
    /// `CPU_INTR_LEAF(leaf)` and `CPU_INTR_LEAF_EN_SET(leaf)`, read only when the vector named a leaf.
    pub leaf: Option<u32>,
    pub leaf_en_set: Option<u32>,
    /// S7a read-only probe fields (`uvm_r620_fault_irq=2`): `CPU_INTR_TOP(0)`, `CPU_INTR_TOP_EN_SET(0)`,
    /// and all 8 VF leaf / leaf-enable registers. `None` when S7a tree dump is not requested.
    pub top: Option<u32>,
    pub top_en_set: Option<u32>,
    pub all_leaves: [Option<u32>; CPU_INTR_LEAVES as usize],
    pub all_leaf_en: [Option<u32>; CPU_INTR_LEAVES as usize],
}

impl RegSnapshot {
    /// GET's PTR field (tu102 dev_vm.h:80).
    pub fn get_index(&self) -> Option<u32> {
        self.get.map(|v| v & PTR_MASK)
    }

    /// PUT's PTR field (tu102 dev_vm.h:92).
    pub fn put_index(&self) -> Option<u32> {
        self.put.map(|v| v & PTR_MASK)
    }

    /// PUT's GETPTR_CORRUPTED (30) and OVERFLOW (31) (tu102 dev_vm.h:94-99).
    pub fn put_flags(&self) -> Option<(bool, bool)> {
        self.put
            .map(|v| (v & PUT_GETPTR_CORRUPTED != 0, v & PUT_OVERFLOW != 0))
    }

    /// PRF_FILTER of PAGE_FAULT_CTRL.
    pub fn prf_filter(&self) -> Option<u32> {
        self.page_fault_ctrl.map(|v| v & PRF_FILTER_MASK)
    }
}

/// Everything the S3a probe learned. Nothing is registered and the CPU writes no register; GSP-RM's handler of
/// [`GMMU_GET_STATIC_INFO_CMD`] does write both fault buffers' SIZE registers (see there).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ProbeReport {
    pub static_info: Answer<GmmuStaticInfo>,
    /// The replayable buffer CPU-RM would register (U3), when the static info came.
    pub geometry: Option<Result<Geometry, Unfit>>,
    /// The kernel interrupt table's replayable-fault entry (U11); `Ok(None)` when the table has none.
    pub intr: Answer<Option<IntrEntry>>,
    /// The leaf register and bit of its stall vector (`intrGetVectorFromEngineId(.., bNonStall = NV_FALSE)`,
    /// kern_gmmu_tu102.c:206).
    pub leaf: Option<LeafBit>,
    /// `subtreeMap[NV2080_INTR_CATEGORY_UVM_OWNED]` (`subtreeMap[5]`) from the 620 interrupt table reply.
    pub uvm_subtree_mask: Option<u64>,
    /// All 8 `subtreeMap[0..8]` entries from the 620 interrupt table reply (for S7a diagnostics).
    pub subtree_map: Option<[u64; INTR_CATEGORY_ENUM_COUNT]>,
    /// The kernel interrupt table's `MC_ENGINE_IDX_GSP` (`50`) entry (for S7a / Phase 2 visibility).
    pub gsp_entry: Option<IntrEntry>,
    pub regs: RegSnapshot,
}

impl ProbeReport {
    /// Whether the replayable leaf bit is pending and enabled, when both were read.
    pub fn leaf_bits(&self) -> Option<(bool, bool)> {
        let lb = self.leaf?;
        Some((
            self.regs.leaf? & lb.mask() != 0,
            self.regs.leaf_en_set? & lb.mask() != 0,
        ))
    }

    /// Whether the probed replayable fault `LeafBit` is valid and its subtree (`leaf / 2`) belongs to
    /// `subtreeMap[NV2080_INTR_CATEGORY_UVM_OWNED]` (managed plan S7 invariant).
    pub fn leaf_in_uvm_subtree(&self) -> bool {
        let (Some(lb), Some(mask)) = (self.leaf, self.uvm_subtree_mask) else {
            return false;
        };
        lb.in_subtree_mask(mask)
    }
}

/// The S3a probe (plan stage S3 mode 1): [`GMMU_GET_STATIC_INFO_CMD`] (the replayable buffer size, U3) and
/// [`INTR_GET_KERNEL_TABLE_CMD`] (the replayable vector, U11) on GSP-RM's internal client and subdevice, in that
/// order, then reads of the replayable buffer's GET(1), PUT(1) and PAGE_FAULT_CTRL and, when the vector names a leaf,
/// of its CPU_INTR_LEAF and CPU_INTR_LEAF_EN_SET (U5, U11), in that order. The CPU only reads registers and
/// registers nothing, but the first control is not read-only on the GPU: GSP-RM answers it with the `_SET_DEFAULT`
/// read-modify-write of both fault buffers' `MMU_FAULT_BUFFER_SIZE` registers (kern_gmmu.c:3181-3186,
/// kern_gmmu_tu102.c:548-566), the write stock CPU-RM triggers once per GSP boot (kern_gmmu.c:165-191); the probe
/// triggers it once per R620 session, at the first UVM_REGISTER_GPU. `table` is the caller's buffer for the interrupt
/// table ([`INTR_GET_KERNEL_TABLE_PARAMS`], 0x850 bytes, too big for a kernel stack frame); it is zeroed before the
/// control. A failed control does not stop the register reads, which need nothing from it but the leaf.
pub fn probe(io: &mut impl ProbeIo, table: &mut [u8]) -> ProbeReport {
    probe_with_irq_tree(io, table, false)
}

/// Like [`probe`], and when `full_irq_tree` is true (managed plan S7a read-only probe, `uvm_r620_fault_irq=2`),
/// additionally reads `CPU_INTR_TOP(0)`, `CPU_INTR_TOP_EN_SET(0)`, and all 8 `CPU_INTR_LEAF` / `CPU_INTR_LEAF_EN_SET`
/// registers (still zero CPU register writes).
pub fn probe_with_irq_tree(
    io: &mut impl ProbeIo,
    table: &mut [u8],
    full_irq_tree: bool,
) -> ProbeReport {
    let mut si = [0u8; GMMU_GET_STATIC_INFO_PARAMS];
    let static_info = match io.internal_control(GMMU_GET_STATIC_INFO_CMD, &mut si) {
        Ok(0) => match GmmuStaticInfo::decode(&si) {
            Some(s) => Answer::Ok(s),
            None => Answer::Malformed,
        },
        Ok(st) => Answer::Status(st),
        Err(e) => Answer::Errno(e),
    };
    let geometry = match static_info {
        Answer::Ok(s) => Some(s.replayable()),
        _ => None,
    };
    let mut uvm_subtree_mask = None;
    let mut subtree_map = None;
    let mut gsp_entry = None;
    let intr = if table.len() < INTR_GET_KERNEL_TABLE_PARAMS {
        Answer::Malformed
    } else {
        let t = &mut table[..INTR_GET_KERNEL_TABLE_PARAMS];
        le::idx::zero(t);
        match io.internal_control(INTR_GET_KERNEL_TABLE_CMD, t) {
            Ok(0) => match intr_table_entry(t, MC_ENGINE_IDX_REPLAYABLE_FAULT) {
                Ok(e) => {
                    if let Ok(maps) = intr_subtree_maps(t) {
                        uvm_subtree_mask = Some(maps[INTR_CATEGORY_UVM_OWNED]);
                        subtree_map = Some(maps);
                    }
                    if let Ok(ge) = intr_table_entry(t, MC_ENGINE_IDX_GSP) {
                        gsp_entry = ge;
                    }
                    Answer::Ok(e)
                }
                Err(_) => Answer::Malformed,
            },
            Ok(st) => Answer::Status(st),
            Err(e) => Answer::Errno(e),
        }
    };
    let leaf = match intr {
        Answer::Ok(Some(e)) => LeafBit::of(e.vector_stall),
        _ => None,
    };
    // Construct `ProbeReport` directly with `regs` initialized in place (avoiding a separate
    // 184-byte `RegSnapshot` local whose move into `ProbeReport.regs` triggers an LTO `memcpy`
    // call under kernel codegen checks; `black_box(None)` avoids lowering array init to `memset`).
    let mut report = ProbeReport {
        static_info,
        geometry,
        intr,
        leaf,
        uvm_subtree_mask,
        subtree_map,
        gsp_entry,
        regs: RegSnapshot {
            get: io.read32(VF_FAULT_BUFFER_GET),
            put: io.read32(VF_FAULT_BUFFER_PUT),
            page_fault_ctrl: io.read32(VF_PAGE_FAULT_CTRL),
            leaf: None,
            leaf_en_set: None,
            top: None,
            top_en_set: None,
            all_leaves: [core::hint::black_box(None); CPU_INTR_LEAVES as usize],
            all_leaf_en: [core::hint::black_box(None); CPU_INTR_LEAVES as usize],
        },
    };
    if let Some(lb) = leaf {
        report.regs.leaf = io.read32(lb.leaf_reg());
        report.regs.leaf_en_set = io.read32(lb.leaf_en_set_reg());
    }
    if full_irq_tree {
        report.regs.top = io.read32(VF_CPU_INTR_TOP);
        report.regs.top_en_set = io.read32(VF_CPU_INTR_TOP_EN_SET);
        for i in 0..CPU_INTR_LEAVES as usize {
            let off = 4 * i as u32;
            report.regs.all_leaves[i] = io.read32(VF_CPU_INTR_LEAF + off);
            report.regs.all_leaf_en[i] = io.read32(VF_CPU_INTR_LEAF_EN_SET + off);
        }
    }
    report
}

/// Zeroes `p` 8 bytes at a time using an opaque `black_box(0u64)` word so LLVM emits a tight
/// 64-bit store loop instead of a `memset` libcall (`check_kernel_module.py`) or 24 KiB of
/// byte-by-byte barriers (8x fewer opaque stores than `le::idx::zero` on fault register buffers).
pub(crate) fn zero_bytes_u64(p: &mut [u8]) {
    let zero_word = core::hint::black_box(0u64).to_ne_bytes();
    let (chunks, rem) = p.as_chunks_mut::<8>();
    for chunk in chunks {
        *chunk = zero_word;
    }
    for b in rem {
        *b = core::hint::black_box(0u8);
    }
}

// ---- the fault packet (uvm_turing_fault_buffer.c, uvm_ampere_fault_buffer.c, uvm_ampere_mmu.c) ----

/// `NV_PFAULT_MMU_ENG_ID_GRAPHICS` (hwref/turing/tu102/dev_fault.h:28, hwref/ampere/ga100/dev_fault.h:29).
pub const MMU_ENG_ID_GRAPHICS: u16 = 64;
/// `NV_PFAULT_MMU_ENG_ID_BAR1` (hwref/ampere/ga100/dev_fault.h:34).
pub const MMU_ENG_ID_BAR1: u16 = 128;
/// `MAX_SUBCONTEXTS` (uvm_turing_fault_buffer.c:138).
pub const MAX_SUBCONTEXTS: u16 = 64;
/// `PAGE_SIZE` on x86-64: stock aligns the fault address down to it (`UVM_PAGE_ALIGN_DOWN`,
/// uvm_gpu_replayable_faults.c:895-897).
pub const PAGE_SIZE: u64 = 0x1000;

/// `uvm_fault_type_t` (uvm_hal_types.h:355-385) in stock's order; everything from [`FaultType::PdeSize`] on is fatal.
#[repr(u8)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
pub enum FaultType {
    #[default]
    InvalidPde = 0,
    InvalidPte,
    Atomic,
    Write,
    Read,
    PdeSize,
    VaLimitViolation,
    UnboundInstBlock,
    PrivViolation,
    PitchMaskViolation,
    WorkCreation,
    UnsupportedAperture,
    CompressionFailure,
    UnsupportedKind,
    RegionViolation,
    Poisoned,
    CcViolation,
    /// `UVM_FAULT_TYPE_COUNT`: a hardware value stock does not know (it asserts).
    Count,
}

impl FaultType {
    /// `uvm_hal_turing_fault_buffer_get_fault_type` (uvm_turing_fault_buffer.c:490-533) over
    /// `NV_PFAULT_FAULT_TYPE_*` (hwref/turing/tu102/dev_fault.h:201-216).
    pub const fn from_hw(v: u32) -> Self {
        match v {
            0x0 => Self::InvalidPde,
            0x2 => Self::InvalidPte,
            0x6 => Self::Write,
            0xf => Self::Atomic,
            0x7 => Self::Read,
            0x1 => Self::PdeSize,
            0x3 => Self::VaLimitViolation,
            0x4 => Self::UnboundInstBlock,
            0x5 => Self::PrivViolation,
            0x8 => Self::PitchMaskViolation,
            0x9 => Self::WorkCreation,
            0xa => Self::UnsupportedAperture,
            0xb => Self::CompressionFailure,
            0xc => Self::UnsupportedKind,
            0xd => Self::RegionViolation,
            0xe => Self::Poisoned,
            _ => Self::Count,
        }
    }

    /// `>= UVM_FAULT_TYPE_FATAL` (uvm_hal_types.h:369-372).
    pub const fn is_fatal_type(self) -> bool {
        self as u8 >= Self::PdeSize as u8
    }
}

/// `uvm_fault_access_type_t` (uvm_hal_types.h:284-292), ordered by intrusiveness as stock compares it
/// (`cmp_access_type`, uvm_gpu_replayable_faults.c:712-724).
#[repr(u8)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
pub enum Access {
    #[default]
    Prefetch = 0,
    Read,
    Write,
    AtomicWeak,
    AtomicStrong,
    /// `UVM_FAULT_ACCESS_TYPE_COUNT`: an unknown hardware value (stock asserts).
    Count,
}

impl Access {
    /// `get_fault_access_type` (uvm_turing_fault_buffer.c:267-291) over `NV_PFAULT_ACCESS_TYPE_*`
    /// (hwref/turing/tu102/dev_fault.h:378-392).
    pub const fn from_hw(v: u32) -> Self {
        match v {
            0x8 | 0x0 => Self::Read,
            0x9 | 0x1 => Self::Write,
            0xa | 0x2 => Self::AtomicStrong,
            0x4 => Self::AtomicWeak,
            0xb | 0x3 => Self::Prefetch,
            _ => Self::Count,
        }
    }

    /// `uvm_fault_access_type_mask_bit`.
    pub const fn mask_bit(self) -> u8 {
        1 << (self as u8)
    }
}

/// `uvm_fault_client_type_t` (uvm_hal_types.h:390-395).
#[repr(u8)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ClientType {
    #[default]
    Gpc = 0,
    Hub,
}

/// `uvm_mmu_engine_type_t` (uvm_hal_types.h:399-405).
#[repr(u8)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum EngineType {
    #[default]
    Graphics = 0,
    Host,
    Ce,
}

/// `uvm_aperture_t` of an instance pointer: VID or SYS (`get_fault_inst_aperture`, uvm_turing_fault_buffer.c:169-184).
#[repr(u8)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
pub enum Aperture {
    #[default]
    Vid = 0,
    Sys,
    /// `UVM_APERTURE_MAX`: the reserved hardware value 1 (stock asserts).
    Invalid,
}

/// A decoded replayable fault, the fields of `uvm_fault_buffer_entry_t` (uvm_hal_types.h:455-520) that the fetch,
/// the lookup and a cancel use. Valid all-zero.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Fault {
    pub inst_aperture: Aperture,
    /// `instance_ptr.address`: the 4 KiB-aligned instance block address.
    pub inst_ptr: u64,
    /// The canonical, page-aligned fault address.
    pub fault_address: u64,
    pub timestamp: u64,
    pub fault_type: FaultType,
    pub access: Access,
    pub client_type: ClientType,
    pub client_id: u16,
    pub gpc_id: u8,
    pub utlb_id: u16,
    pub mmu_engine_id: u16,
    pub engine_type: EngineType,
    pub ve_id: u8,
    pub is_replayable: bool,
    pub is_virtual: bool,
    pub in_protected_mode: bool,
    pub replayable_fault_en: bool,
    /// `is_fatal` (uvm_gpu_replayable_faults.c:905-906): a fatal type that is not a prefetch.
    pub is_fatal: bool,
    // ---- the fetch's coalescing (uvm_gpu_replayable_faults.c:737-804) ----
    pub filtered: bool,
    pub num_instances: u32,
    pub access_type_mask: u8,
}

/// What the decoder needs to know of the GPU and the CPU.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DecodeCtx {
    /// `utlb_per_gpc_count`: `maxTpcPerGpcCount * 2 + 1` on Ada (`uvm_ada_get_utlbs_per_gpc`,
    /// uvm_ada_fault_buffer.h:77-82; uvm_ada.c:35).
    pub utlb_per_gpc: u16,
    /// `fault_buffer.replayable.utlb_count`: `maxGpcCount * utlb_per_gpc` (uvm_ada.c:37).
    pub utlb_count: u16,
    /// `uvm_cpu_num_va_bits()`: `fls64(TASK_SIZE - 1) + 1` (uvm_common.h:360-363): 48 with 4-level paging, 57 with 5.
    pub cpu_va_bits: u8,
}

/// `num_va_bits_turing` (uvm_turing_mmu.c:201-204), Ada's through the Ampere MMU mode (uvm_ampere_mmu.c:63-76).
pub const GPU_VA_BITS: u8 = 49;

/// `uvm_parent_gpu_canonical_address` (uvm_gpu.c:459-489) on x86-64 for a 49-bit GPU.
pub const fn canonical_address(addr: u64, cpu_va_bits: u8) -> u64 {
    let gpu_shift = GPU_VA_BITS as u32;
    let cpu_shift = cpu_va_bits as u32;
    let shift = if cpu_shift > gpu_shift {
        48
    } else if gpu_shift == 57 {
        gpu_shift
    } else {
        cpu_shift
    };
    if shift == 0 || shift >= 64 {
        return addr;
    }
    let canon = (((addr << (64 - shift)) as i64) >> (64 - shift)) as u64;
    if (canon << (64 - gpu_shift)) != (addr << (64 - gpu_shift)) {
        return addr;
    }
    canon
}

/// `NV_PFAULT_CLIENT_HUB_*` copy-engine clients on GA100 (`client_id_ce`, uvm_ampere_fault_buffer.c:30-46;
/// hwref/ampere/ga100/dev_fault.h:351-427).
const fn client_id_ce(client_id: u16) -> bool {
    matches!(client_id, 0x20..=0x29 | 0x40..=0x45 | 0x01 | 0x02 | 0x18)
}

/// `uvm_hal_ampere_fault_buffer_get_mmu_engine_type` (uvm_ampere_fault_buffer.c:48-75): HOST is
/// `NV_PFAULT_CLIENT_HUB_HOST` 0x06 or `_ESC` 0x63 (dev_fault.h:359, 457).
pub const fn engine_type(client_type: ClientType, client_id: u16) -> EngineType {
    if let ClientType::Hub = client_type {
        if client_id_ce(client_id) {
            return EngineType::Ce;
        }
        if client_id == 0x06 || client_id == 0x63 {
            return EngineType::Host;
        }
    }
    EngineType::Graphics
}

/// `uvm_hal_turing_fault_buffer_get_ve_id` (uvm_turing_fault_buffer.c:136-151): the subcontext of a graphics fault,
/// `mmu_engine_id - NV_PFAULT_MMU_ENG_ID_GRAPHICS`; 0 for the other engines. Stock asserts the result is below 64 and
/// truncates it to a byte; here an id outside `[64, 128)` gives 0 (no subcontext).
pub const fn ve_id(mmu_engine_id: u16, engine: EngineType) -> u8 {
    if let EngineType::Graphics = engine {
        if mmu_engine_id >= MMU_ENG_ID_GRAPHICS
            && mmu_engine_id - MMU_ENG_ID_GRAPHICS < MAX_SUBCONTEXTS
        {
            return (mmu_engine_id - MMU_ENG_ID_GRAPHICS) as u8;
        }
    }
    0
}

/// `uvm_hal_ampere_mmu_client_id_to_utlb_id` (uvm_ampere_mmu.c:79-140) over the GA100 GPC clients
/// (hwref/ampere/ga100/dev_fault.h:241-279) and `UVM_AMPERE_GPC_UTLB_ID_*` (uvm_ampere_fault_buffer.h:59-79). Stock
/// asserts on any other client and returns 0.
pub const fn gpc_utlb_id(client_id: u16) -> u16 {
    match client_id {
        0x10..=0x12 => 0,
        0x00 => 1,
        0x01 | 0x08 | 0x29 => 2,
        0x02 => 3,
        0x03 | 0x09 | 0x2a => 4,
        0x04 => 5,
        0x05 | 0x0a | 0x2b => 6,
        0x06 => 7,
        0x07 | 0x0b | 0x2c => 8,
        0x21 => 9,
        0x22 | 0x0c | 0x2d => 10,
        0x23 => 11,
        0x24 | 0x0d | 0x2e => 12,
        0x25 => 13,
        0x26 | 0x0e | 0x2f => 14,
        0x27 => 15,
        0x28 | 0x0f | 0x30 => 16,
        _ => 0,
    }
}

/// `parse_fault_entry_common` (uvm_turing_fault_buffer.c:316-395) of one `NVC369_BUF_ENTRY` (clc369.h), plus what
/// `fetch_fault_buffer_entries` derives right after the parse (the page alignment and `is_fatal`,
/// uvm_gpu_replayable_faults.c:895-906). The VALID bit is the caller's ([`Ring::fetch`]). Where stock asserts on a
/// value it does not know, the decode keeps a defined value instead: aperture [`Aperture::Invalid`], fault type and
/// access [`FaultType::Count`] / [`Access::Count`] (a fatal type), a uTLB id outside `utlb_count` 0.
pub fn decode(w: &[u32; 8], ctx: &DecodeCtx) -> Fault {
    let pkt = FaultPacket::decode(w);
    let inst_aperture = match pkt.inst_aperture {
        fault_packet::InstAperture::Video => Aperture::Vid,
        fault_packet::InstAperture::SystemCoherent
        | fault_packet::InstAperture::SystemNonCoherent => Aperture::Sys,
        fault_packet::InstAperture::Unknown(_) => Aperture::Invalid,
    };
    let fault_address = canonical_address(pkt.fault_addr, ctx.cpu_va_bits) & !(PAGE_SIZE - 1);
    let fault_type = FaultType::from_hw(u32::from(pkt.fault_type));
    let access = match pkt.access_type {
        fault_packet::AccessType::Read => Access::Read,
        fault_packet::AccessType::Write => Access::Write,
        fault_packet::AccessType::AtomicStrong => Access::AtomicStrong,
        fault_packet::AccessType::AtomicWeak => Access::AtomicWeak,
        fault_packet::AccessType::Prefetch => Access::Prefetch,
        fault_packet::AccessType::Unknown(_) => Access::Count,
    };
    let client_type = match pkt.client_type {
        fault_packet::ClientType::Gpc => ClientType::Gpc,
        fault_packet::ClientType::Hub => ClientType::Hub,
    };
    let client_id = u16::from(pkt.client_id);
    let gpc_id = pkt.gpc_id;
    let mmu_engine_id = pkt.engine_id;
    let engine = engine_type(client_type, client_id);
    let utlb_id = match client_type {
        ClientType::Gpc => {
            let local = gpc_utlb_id(client_id);
            let id = u32::from(gpc_id) * u32::from(ctx.utlb_per_gpc) + u32::from(local);
            if local < ctx.utlb_per_gpc && id < u32::from(ctx.utlb_count) {
                id as u16
            } else {
                0
            }
        }
        ClientType::Hub => 0,
    };
    let is_fatal = fault_type.is_fatal_type() && access != Access::Prefetch;
    Fault {
        inst_aperture,
        inst_ptr: pkt.inst_ptr,
        fault_address,
        timestamp: pkt.timestamp,
        fault_type,
        access,
        client_type,
        client_id,
        gpc_id,
        utlb_id,
        mmu_engine_id,
        engine_type: engine,
        ve_id: ve_id(mmu_engine_id, engine),
        is_replayable: pkt.replayable,
        // `is_fault_address_virtual` (uvm_turing_fault_buffer.c:293-314): PHYS_* false, VIRT_* true, and (after its
        // assertion) a non-zero value for anything else (including unknown access codes).
        is_virtual: pkt.is_virtual
            || matches!(pkt.access_type, fault_packet::AccessType::Unknown(_)),
        in_protected_mode: pkt.protected_mode,
        replayable_fault_en: pkt.replayable_en,
        is_fatal,
        filtered: false,
        num_instances: 0,
        access_type_mask: 0,
    }
}

/// `NVC369_BUF_ENTRY_VALID` (clc369.h, dword 7 bit 31).
pub const fn entry_is_valid(w: &[u32; 8]) -> bool {
    FaultPacket::is_valid_raw(w)
}

/// The fetch also logs unexpected fatal prefetch faults: a fatal type other than UNSUPPORTED_APERTURE, CC_VIOLATION,
/// REGION_VIOLATION, POISONED and WORK_CREATION (uvm_gpu_replayable_faults.c:908-929).
pub const fn is_unexpected_fatal_prefetch(f: &Fault) -> bool {
    f.fault_type.is_fatal_type()
        && matches!(f.access, Access::Prefetch)
        && !matches!(
            f.fault_type,
            FaultType::UnsupportedAperture
                | FaultType::CcViolation
                | FaultType::RegionViolation
                | FaultType::Poisoned
                | FaultType::WorkCreation
        )
}

// ---- the ring (uvm_gpu_replayable_faults.c, uvm_turing_fault_buffer.c:87-134) ----

/// The replayable buffer as the poller sees it: the GET and PUT registers and the packets in the CPU-cached buffer.
/// The implementor orders the reads: [`FaultHw::read_entry`] after a [`FaultHw::entry_is_valid`] that returned true
/// is ordered after it (stock's `smp_mb__after_atomic`, uvm_gpu_replayable_faults.c:887-888).
pub trait FaultHw {
    /// The PUT register, raw.
    fn read_put(&mut self) -> u32;
    /// The GET register, raw.
    fn read_get(&mut self) -> u32;
    /// One write of the GET register.
    fn write_get(&mut self, raw: u32);
    fn entry_is_valid(&mut self, index: u32) -> bool;
    fn read_entry(&mut self, index: u32) -> [u32; 8];
    /// `WRITE_HWCONST_MW(fault_entry, C369, BUF_ENTRY, VALID, FALSE)` (uvm_turing_fault_buffer.c:468-483).
    fn clear_valid(&mut self, index: u32);
    /// One step of `UVM_SPIN_WHILE` while an entry is not valid yet: `false` gives up (the bounded deviation of the
    /// stock loop, which spins until the entry is valid or the global status is an error).
    fn relax(&mut self) -> bool;
}

/// `fault_fetch_mode_t` (uvm_gpu_replayable_faults.c:726-735).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FetchMode {
    /// Stop at the first entry that is not ready, once at least one entry was fetched.
    BatchReady,
    /// Fetch every entry before PUT, waiting for each.
    All,
}

/// `uvm_perf_fault_batch_count`'s default (uvm_gpu_replayable_faults.c:72-77): the most entries one fetch caches.
pub const MAX_BATCH: usize = 256;
/// `UVM_PERF_FAULT_MAX_BATCHES_PER_SERVICE_DEFAULT` (uvm_gpu_replayable_faults.c:103).
pub const MAX_BATCHES_PER_SERVICE: u32 = 20;
/// The most uTLBs a batch tracks: stock's `utlb_id` is an `NvU16` and its table `utlb_count` long; AD102's is
/// `maxGpcCount * (2 * maxTpcPerGpcCount + 1)`. A uTLB id at or past this bound is counted as uTLB 0.
pub const MAX_UTLBS: usize = 256;

/// `uvm_fault_utlb_info_t`: the uTLB's pending coalesced faults and its last one.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Utlb {
    pub num_pending_faults: u32,
    pub has_fatal_faults: bool,
    /// Index into [`Batch::faults`] of its last coalesced fault.
    pub last_fault: u16,
}

/// `uvm_fault_service_batch_context_t`'s fetch part. Valid all-zero; large, so it lives on the heap in the kernel.
#[derive(Clone, Copy, Debug)]
pub struct Batch {
    pub faults: [Fault; MAX_BATCH],
    pub utlbs: [Utlb; MAX_UTLBS],
    pub max_utlb_id: u16,
    pub num_cached_faults: u32,
    pub num_coalesced_faults: u32,
    pub is_single_instance_ptr: bool,
    /// Index of the last coalesced fault of the whole batch; valid when `num_cached_faults > 0`.
    pub last_fault: u16,
    /// Faults whose type is fatal on a prefetch other than the expected kinds (stock logs each).
    pub unexpected_fatal_prefetch: u32,
}

impl Default for Batch {
    fn default() -> Self {
        Self {
            faults: [Fault::default(); MAX_BATCH],
            utlbs: [Utlb::default(); MAX_UTLBS],
            max_utlb_id: 0,
            num_cached_faults: 0,
            num_coalesced_faults: 0,
            is_single_instance_ptr: true,
            last_fault: 0,
            unexpected_fatal_prefetch: 0,
        }
    }
}

/// `cmp_fault_instance_ptr` (uvm_gpu_replayable_faults.c:679-688) == 0: the same instance pointer (aperture and
/// address) and VEID.
pub fn same_instance(a: &Fault, b: &Fault) -> bool {
    a.inst_aperture == b.inst_aperture && a.inst_ptr == b.inst_ptr && a.ve_id == b.ve_id
}

/// How a fetch ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FetchEnd {
    /// GET reached PUT, the batch filled, or (BatchReady) an entry was not ready after others were fetched.
    Done,
    /// An entry stayed invalid for the whole spin budget ([`FaultHw::relax`] gave up); GET points at it.
    GaveUp,
}

/// The replayable buffer's software state (`uvm_replayable_fault_buffer_t`'s `max_faults`, `cached_get`,
/// `cached_put`) and what the poller noticed.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Ring {
    pub max_faults: u32,
    pub cached_get: u32,
    pub cached_put: u32,
    /// PUT reads with GETPTR_CORRUPTED set (stock asserts it is clear, uvm_turing_fault_buffer.c:91-93).
    pub corrupted_seen: u32,
    /// PUT reads with OVERFLOW set (stock clears it with every GET write, :124-132).
    pub overflow_seen: u32,
    /// PUT reads whose index was past the buffer; [`Ring::read_put`] keeps `cached_put` then.
    pub put_out_of_range: u32,
}

impl Ring {
    pub const fn new(max_faults: u32) -> Self {
        Self {
            max_faults,
            cached_get: 0,
            cached_put: 0,
            corrupted_seen: 0,
            overflow_seen: 0,
            put_out_of_range: 0,
        }
    }

    /// `fault_buffer_reinit_replayable_faults` (uvm_gpu_replayable_faults.c:120-136) without the prefetch toggle:
    /// GET and PUT read back into the cached copies.
    pub fn reinit(&mut self, hw: &mut impl FaultHw) {
        let get = hw.read_get() & PTR_MASK;
        self.cached_get = if get < self.max_faults { get } else { 0 };
        self.cached_put = self.read_put(hw);
    }

    /// `uvm_hal_turing_fault_buffer_read_put` (uvm_turing_fault_buffer.c:87-95): PUT's PTR field. A PUT past the
    /// buffer (stock would walk off it) leaves the cached PUT as it was.
    pub fn read_put(&mut self, hw: &mut impl FaultHw) -> u32 {
        let raw = hw.read_put();
        if raw & PUT_GETPTR_CORRUPTED != 0 {
            self.corrupted_seen = self.corrupted_seen.saturating_add(1);
        }
        if raw & PUT_OVERFLOW != 0 {
            self.overflow_seen = self.overflow_seen.saturating_add(1);
        }
        let index = raw & PTR_MASK;
        if index >= self.max_faults {
            self.put_out_of_range = self.put_out_of_range.saturating_add(1);
            return self.cached_put;
        }
        index
    }

    /// `write_get` (uvm_gpu_replayable_faults.c:545-559): only a changed GET is written, through
    /// `uvm_hal_turing_fault_buffer_write_get` (uvm_turing_fault_buffer.c:105-134): the index alone, then (no
    /// confidential computing) the index with GETPTR_CORRUPTED_CLEAR and OVERFLOW_CLEAR, so clearing OVERFLOW cannot
    /// collide with a fault arriving on the same cycle.
    pub fn write_get(&mut self, hw: &mut impl FaultHw, get: u32) {
        if self.cached_get == get {
            return;
        }
        self.cached_get = get;
        Self::hal_write_get(hw, get);
    }

    /// The two GET writes of `uvm_hal_turing_fault_buffer_write_get`.
    pub fn hal_write_get(hw: &mut impl FaultHw, index: u32) {
        let get = index & PTR_MASK;
        hw.write_get(get);
        hw.write_get(get | GET_GETPTR_CORRUPTED_CLEAR | GET_OVERFLOW_CLEAR);
    }

    fn next(&self, i: u32) -> u32 {
        let n = i.saturating_add(1);
        if n >= self.max_faults {
            0
        } else {
            n
        }
    }

    /// `uvm_parent_gpu_replayable_faults_pending` (uvm_gpu_replayable_faults.c:312-334).
    pub fn pending(&mut self, hw: &mut impl FaultHw) -> bool {
        if self.max_faults == 0 {
            return false;
        }
        if self.cached_get != self.cached_put {
            return true;
        }
        if !hw.entry_is_valid(self.cached_get) {
            self.cached_put = self.read_put(hw);
            if self.cached_get == self.cached_put {
                return false;
            }
        }
        true
    }

    /// `fetch_fault_buffer_entries` (uvm_gpu_replayable_faults.c:824-993): reads PUT when GET caught up with the
    /// cached one, then for each entry up to PUT (at most `max_batch` in BatchReady mode): waits for VALID (in
    /// BatchReady mode an entry not ready ends a batch that has one), decodes it, clears VALID, coalesces it
    /// (`fetch_fault_buffer_try_merge_entry`, :766-804: the last fault of its uTLB, or of the batch when the instance
    /// matches and the access is not more intrusive), and finally writes GET once. `max_batch` is clamped to
    /// [`MAX_BATCH`] and to the buffer (`max_batch_size`, :152-156). Either mode caches at most [`MAX_BATCH`] entries
    /// (stock's ALL mode can cache the whole buffer); the rest stay for the next fetch.
    pub fn fetch(
        &mut self,
        hw: &mut impl FaultHw,
        mode: FetchMode,
        max_batch: u32,
        ctx: &DecodeCtx,
        b: &mut Batch,
    ) -> FetchEnd {
        let cap = (max_batch.max(1).min(self.max_faults) as usize).min(MAX_BATCH);
        let mut get = self.cached_get;
        if get == self.cached_put {
            self.cached_put = self.read_put(hw);
        }
        let put = self.cached_put;
        b.is_single_instance_ptr = true;
        b.last_fault = 0;
        for u in 0..=(b.max_utlb_id as usize).min(MAX_UTLBS - 1) {
            b.utlbs[u].num_pending_faults = 0;
            b.utlbs[u].has_fatal_faults = false;
        }
        b.max_utlb_id = 0;
        b.unexpected_fatal_prefetch = 0;
        let mut fault_index = 0usize;
        let mut num_coalesced = 0u32;
        let mut end = FetchEnd::Done;
        if self.max_faults == 0 {
            b.num_cached_faults = 0;
            b.num_coalesced_faults = 0;
            return end;
        }
        'entries: while get != put && (mode == FetchMode::All || fault_index < cap) {
            if fault_index >= MAX_BATCH {
                break;
            }
            while !hw.entry_is_valid(get) {
                if mode == FetchMode::BatchReady && fault_index > 0 {
                    break 'entries;
                }
                if !hw.relax() {
                    end = FetchEnd::GaveUp;
                    break 'entries;
                }
            }
            let words = hw.read_entry(get);
            let mut cur = decode(&words, ctx);
            hw.clear_valid(get);
            if is_unexpected_fatal_prefetch(&cur) {
                b.unexpected_fatal_prefetch = b.unexpected_fatal_prefetch.saturating_add(1);
            }
            let utlb = if (cur.utlb_id as usize) < MAX_UTLBS {
                cur.utlb_id as usize
            } else {
                0
            };
            if utlb as u16 > b.max_utlb_id {
                b.max_utlb_id = utlb as u16;
            }
            let mut same = true;
            let mut merged = false;
            if fault_index > 0 {
                let last = b.last_fault as usize;
                same = same_instance(&cur, &b.faults[last]);
                if !cur.is_fatal {
                    merged = try_merge(b, &mut cur, fault_index, utlb, same);
                }
            }
            if !merged {
                if b.is_single_instance_ptr && !same {
                    b.is_single_instance_ptr = false;
                }
                cur.num_instances = 1;
                cur.access_type_mask = cur.access.mask_bit();
                b.utlbs[utlb].num_pending_faults =
                    b.utlbs[utlb].num_pending_faults.saturating_add(1);
                b.utlbs[utlb].last_fault = fault_index as u16;
                b.last_fault = fault_index as u16;
                num_coalesced += 1;
            }
            b.faults[fault_index] = cur;
            fault_index += 1;
            get = self.next(get);
        }
        self.write_get(hw, get);
        b.num_cached_faults = fault_index as u32;
        b.num_coalesced_faults = num_coalesced;
        end
    }

    /// `fault_buffer_flush_locked` (uvm_gpu_replayable_faults.c:600-658) without the replay tracker wait and the
    /// replay push (the caller's, step S3b): with `update_put` PUT is read first; every entry from GET to PUT is
    /// waited for and skipped (VALID cleared, `fault_buffer_skip_replayable_entry` :587-598); GET is written once.
    /// On a spin that gives up, GET is written at the entry that was not ready.
    pub fn flush(&mut self, hw: &mut impl FaultHw, update_put: bool) -> FetchEnd {
        if self.max_faults == 0 {
            return FetchEnd::Done;
        }
        if update_put {
            self.cached_put = self.read_put(hw);
        }
        let mut get = self.cached_get;
        let put = self.cached_put;
        while get != put {
            while !hw.entry_is_valid(get) {
                if !hw.relax() {
                    self.write_get(hw, get);
                    return FetchEnd::GaveUp;
                }
            }
            hw.clear_valid(get);
            get = self.next(get);
        }
        self.write_get(hw, get);
        FetchEnd::Done
    }
}

/// `fetch_fault_buffer_merge_entry` (uvm_gpu_replayable_faults.c:737-764) of `cur` (about to be stored at
/// `cur_index`) into the fault at `last`: the representative is the more intrusive access; the other is filtered.
fn merge_entry(b: &mut Batch, cur: &mut Fault, last: usize) {
    let l = &mut b.faults[last];
    l.num_instances = l.num_instances.saturating_add(1);
    l.access_type_mask |= cur.access.mask_bit();
    if cur.access > l.access {
        cur.access_type_mask = l.access_type_mask;
        cur.num_instances = l.num_instances;
        l.filtered = true;
    } else {
        cur.filtered = true;
    }
}

/// `fetch_fault_buffer_try_merge_entry` (uvm_gpu_replayable_faults.c:766-804).
fn try_merge(b: &mut Batch, cur: &mut Fault, cur_index: usize, utlb: usize, same: bool) -> bool {
    let t = b.utlbs[utlb];
    let tlb_last = t.last_fault as usize;
    let is_last_tlb_fault = t.num_pending_faults > 0
        && !b.faults[tlb_last].is_fatal
        && cur.client_type == b.faults[tlb_last].client_type
        && same_instance(cur, &b.faults[tlb_last])
        && cur.fault_address == b.faults[tlb_last].fault_address;
    let global = b.last_fault as usize;
    let is_last_fault = same
        && !b.faults[global].is_fatal
        && cur.client_type == b.faults[global].client_type
        && cur.fault_address == b.faults[global].fault_address
        && cur.access <= b.faults[global].access;
    if is_last_tlb_fault {
        let more = cur.access > b.faults[tlb_last].access;
        merge_entry(b, cur, tlb_last);
        if more {
            b.utlbs[utlb].last_fault = cur_index as u16;
            if b.last_fault == tlb_last as u16 {
                b.last_fault = cur_index as u16;
            }
        }
        return true;
    }
    if is_last_fault {
        let more = cur.access > b.faults[global].access;
        merge_entry(b, cur, global);
        if more {
            b.last_fault = cur_index as u16;
        }
        return true;
    }
    false
}

// ---- the instance table (uvm_gpu.c:3518-3631, 3779-3895) ----

/// One retained channel as the fault handler's instance table keys it (`uvm_user_channel_t`'s instance pointer,
/// runlist, TSG, subcontext and SMC fields, filled from `UvmGpuChannelInstanceInfo`, uvm_user_channel.c:155-177).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct InstanceEntry {
    pub aperture: Aperture,
    pub inst_ptr: u64,
    pub runlist: u32,
    pub tsg_id: u32,
    pub in_subctx: bool,
    pub subctx_id: u32,
    pub tsg_max_subctx: u32,
    pub smc_ve_id_offset: u32,
    /// The caller's name for the channel's GPU VA space (what the lookup returns).
    pub va_space: u64,
    /// `hw_channel_id` (uvm_user_channel.c:160): the non-replayable path's CHRAM register and doorbell token (managed
    /// plan S4a).
    pub chid: u32,
}

/// What [`lookup`] found for a fault.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Lookup {
    /// The fault's VA space (an entry's `va_space`).
    VaSpace(u64),
    /// No retained channel has the instance pointer: NV_ERR_INVALID_CHANNEL (uvm_gpu.c:3852-3856).
    UnknownInstance,
    /// The channel is in a subcontext, but its TSG has no VA space for the fault's VEID (uvm_gpu.c:3884-3888), or the
    /// VEID is outside the TSG's subcontexts (stock asserts it is not, :3808-3812).
    NoSubcontextVaSpace,
}

/// `uvm_parent_gpu_fault_entry_to_va_space` (uvm_gpu.c:3838-3895) over `entries` (one GPU's retained channels): the
/// channel with the fault's instance pointer (`instance_ptr_to_user_channel`, :3779-3794); a channel not in a
/// subcontext, or a HUB fault (always VEID 0), gives its own VA space; otherwise the SMC-local VEID (`ve_id -
/// smc_engine_ve_id_offset`) selects the VA space registered for that subcontext in the channel's TSG
/// (`user_channel_and_subctx_to_gpu_va_space`, :3796-3836), the TSG's table being shared by every channel of the TSG
/// and keyed by `hw_runlist_id << 32 | tsg.id` (`parent_gpu_add_user_channel_subctx_info`, :3518-3631).
pub fn lookup(entries: &[InstanceEntry], f: &Fault) -> Lookup {
    let Some(ch) = entries
        .iter()
        .find(|e| e.aperture == f.inst_aperture && e.inst_ptr == f.inst_ptr)
    else {
        return Lookup::UnknownInstance;
    };
    if !ch.in_subctx || f.client_type == ClientType::Hub {
        return Lookup::VaSpace(ch.va_space);
    }
    let ve = u32::from(f.ve_id);
    if ve < ch.smc_ve_id_offset {
        return Lookup::NoSubcontextVaSpace;
    }
    let local = ve - ch.smc_ve_id_offset;
    if local >= ch.tsg_max_subctx {
        return Lookup::NoSubcontextVaSpace;
    }
    match entries.iter().find(|e| {
        e.in_subctx && e.runlist == ch.runlist && e.tsg_id == ch.tsg_id && e.subctx_id == local
    }) {
        Some(e) => Lookup::VaSpace(e.va_space),
        None => Lookup::NoSubcontextVaSpace,
    }
}
