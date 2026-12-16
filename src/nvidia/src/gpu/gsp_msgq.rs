//! NVIDIA 620.73.04 (`msgq` v2.0 + MCTP/NVDM + GMCAPI) and 580.178.04 (`SWAP_RX`)
//! GSP-RM sysmem shared-memory message queue, `RMARGS` (`GSP_ARGUMENTS_CACHED`),
//! `LIBOS_ARGS` (`LibosMemoryRegionInitArgument[]`), `GSP_SET_SYSTEM_INFO`, and
//! GSP CPU sequencer core ops.
//!
//! Wire layouts match NVIDIA open-gpu-kernel-modules 620.73.04 (MIT) `src/nvidia/`:
//! - `src/libraries/msgq/msgq.c` & `inc/libraries/msgq/msgq_priv.h` (`msgq` v2.0)
//! - `src/kernel/gpu/gsp/message_queue_cpu.c` & `inc/kernel/gpu/gsp/message_queue_priv.h`
//! - `inc/kernel/gpu/gsp/gsp_init_args.h` (`sizeof(GSP_ARGUMENTS_CACHED) == 200`)
//! - `src/kernel/gpu/gsp/kernel_gsp.c` (`_setupLogBufferBaremetal`, `kgspSetupLibosInitArgs_IMPL`)

use crate::gpu::gsp_boot::{
    program_libos_boot_args_addr, LibosMemoryRegionInitArgument, LibosMemoryRegionKind,
    LibosMemoryRegionLoc,
};
use crate::gpu::gsp_hs_falcon::{
    flcn_off, reset_falcon_ga102, start_falcon_cpu_tu102, wait_falcon_halt, FalconRegs,
    HsFalconExecError,
};
use crate::gpu::gsp_rpc::{
    func, mctp_create_nvdm_header, mctp_create_transport_header, mctp_header_version,
    nvdm_header_type, nvdm_header_vendor_id, pack_message, unpack_message, ContinuationSplitter,
    RpcHeader, MCTP_HEADER_VERSION_1, MCTP_MAGIC, MCTP_MAGIC_SEEN, MCTP_MSG_HEADER_VENDOR_ID_NV,
    MSG_ELEM_HDR_620_NO_ENC, MSG_ELEM_HEADER_BYTES, MSG_PAGE_BYTES, NVDM_TYPE_GMCAPI,
    NVDM_TYPE_RM_RPC, NV_PGSP_CMDQ_TAIL_0, NV_PGSP_MSGQ_HEAD_0, NV_PGSP_MSGQ_TAIL_0,
    NV_PGSP_QUEUE_HEAD_0, RPC_HEADER_BYTES, RPC_MAX_LENGTH,
};
use crate::gpu::gsp_rpc::{GmcApiHeader, GMCAPI_HEADER_BYTES};
use crate::gpu::gsp_sequencer::opcode;
use crate::gpu::registers::RegisterIo;
use crate::le::idx;
use nv_rs_abi::NvStatus;

/// Default command queue bytes (`0x40000` = 256 KiB = 1 header page + 63 message pages).
pub const GSP_CMDQ_BYTES: usize = 0x4_0000;
/// 580.178.04 status queue bytes (`0x40000` = 256 KiB = 1 header page + 63 message pages).
pub const GSP_STATQ_BYTES: usize = 0x4_0000;
/// 620.73.04 status queue bytes (`0x80000` = 512 KiB = 1 header page + 127 message pages).
pub const GSP_STATQ_BYTES_620: usize = 0x8_0000;
/// Shared queue page-table size (`0x1000` = 4 KiB, holds up to 512 64-bit page addresses).
pub const GSP_QUEUE_PT_BYTES: usize = 0x1000;
/// Total shared queue buffer size for 580 (`0x81000` = 516 KiB = 129 pages).
pub const GSP_SHARED_QUEUE_BYTES: usize = GSP_QUEUE_PT_BYTES + GSP_CMDQ_BYTES + GSP_STATQ_BYTES;
/// Total shared queue buffer size for 620 (`0xc1000` = 772 KiB = 193 pages).
pub const GSP_SHARED_QUEUE_BYTES_620: usize =
    GSP_QUEUE_PT_BYTES + GSP_CMDQ_BYTES + GSP_STATQ_BYTES_620;
/// Total 4 KiB pages in the 620 shared queue (`1 + 64 + 128 = 193`).
pub const GSP_SHARED_QUEUE_PAGES_620: u32 = (GSP_SHARED_QUEUE_BYTES_620 / MSG_PAGE_BYTES) as u32;
/// Offset of `cmdq` inside the shared queue buffer (`0x1000`).
pub const GSP_CMDQ_OFFSET: usize = GSP_QUEUE_PT_BYTES;
/// Offset of `statq` inside the shared queue buffer (`0x41000`).
pub const GSP_STATQ_OFFSET: usize = GSP_QUEUE_PT_BYTES + GSP_CMDQ_BYTES;

/// `msgq` v2.0 header version (620.73.04 `msgq_priv.h`).
pub const MSGQ_VERSION_MAJOR_620: u16 = 2;
pub const MSGQ_VERSION_MINOR_620: u16 = 0;

/// 580 `msgqTxHeader.flags` bit 0 (`MSGQ_FLAGS_SWAP_RX = 1`).
pub const MSGQ_FLAGS_SWAP_RX: u32 = 1;
pub const MSGQ_RX_HDR_OFF: usize = 0x20;
pub const MSGQ_ENTRY_OFF: usize = 0x1000;
pub const MSGQ_MSG_COUNT: u32 = ((GSP_CMDQ_BYTES - MSGQ_ENTRY_OFF) / MSG_PAGE_BYTES) as u32;
pub const MSGQ_STATQ_MSG_COUNT_620: u32 =
    ((GSP_STATQ_BYTES_620 - MSGQ_ENTRY_OFF) / MSG_PAGE_BYTES) as u32;

/// Maximum `mctpPayloadSize` in 620.73.04 (`queueElementSizeMax = 16 * 4 KiB = 64 KiB`).
pub const GSP_QUEUE_ELEM_SIZE_MAX_620: usize = 16 * MSG_PAGE_BYTES;

/// `GSP_ARGUMENTS_MAGIC_VALUE` (`' ' << 24 | 'P' << 16 | 'S' << 8 | 'G'`).
pub const GSP_ARGUMENTS_MAGIC_VALUE: u32 = 0x2050_5347;
/// Exact `sizeof(GSP_ARGUMENTS_CACHED)` in 620.73.04 (`gsp_init_args.h`).
pub const GSP_ARGUMENTS_CACHED_BYTES_620: usize = 200;
pub const GSP_ARGUMENTS_FLAG_STACK_IN_DMEM: u64 = 0x02;

/// Exact 580 `rpcGspSetSystemInfo_v17_00` payload size (`0x3a8` = 936 bytes).
pub const GSP_SET_SYSTEM_INFO_BYTES: usize = 0x3a8;
/// Exact 580 `rpcGetGspStaticInfo_v14_00` (`0x41`) payload size (`0x700` = 1792 bytes).
pub const GSP_STATIC_INFO_BYTES: usize = 0x700;
/// Default LIBOS log buffer size (64 KiB).
pub const LIBOS_LOG_BUFFER_BYTES: usize = 0x1_0000;
/// 580 LIBOS3 `LOGINIT` buffer size (`4 KiB`).
pub const LIBOS3_LOGINIT_BYTES: usize = 0x1000;
/// 620 LIBOS3 `LOGROOT` / `LOGRMON` buffer size (`4 KiB`).
pub const LIBOS3_SMALL_LOG_BYTES: usize = 0x1000;
/// 620 `GSP_OOM_REPORT_BUFFER_SIZE` (`16 KiB`, `gsp_oom_report.h`).
pub const GSP_OOM_REPORT_BYTES: usize = 0x4000;
/// 620 `rmStateMonitorBuffer` size (`4 KiB`, `kernel_gsp.c:5240`).
pub const RM_STATE_MONITOR_BYTES: usize = 0x1000;

/// `NV_ERR_BUFFER_TOO_SMALL` (`0x02`) returned when caller-supplied receive scratch is too small
/// for a valid queued frame (retryable without poisoning `rx_broken`).
const NV_ERR_BUFFER_TOO_SMALL: NvStatus = NvStatus(0x02);

/// Parsed subset of 580.178.04 `GspStaticConfigInfo` (`0x700` bytes from `GET_GSP_STATIC_INFO = 0x41`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GspStaticInfo {
    pub gpu_uuid: [u8; 16],
    pub gpu_name: [u8; 64],
    pub gpu_short_name: [u8; 64],
    pub chip_sub_rev: u8,
    pub internal_client: u32,
    pub internal_subdevice: u32,
}

impl GspStaticInfo {
    pub const fn empty() -> Self {
        Self {
            gpu_uuid: [0; 16],
            gpu_name: [0; 64],
            gpu_short_name: [0; 64],
            chip_sub_rev: 0,
            internal_client: 0,
            internal_subdevice: 0,
        }
    }

    pub fn parse_into(buf: &[u8], out: &mut Self) -> bool {
        if buf.len() < GSP_STATIC_INFO_BYTES {
            return false;
        }
        let gid_off = crate::gpu::ga10x_gsp::static_info::GID;
        let gid_len = idx::u32(buf, gid_off + 8) as usize;
        let Some(uuid) =
            crate::gpu::ga10x_gsp::decode_gid_uuid(gid_len, &buf[gid_off + 12..gid_off + 12 + 256])
        else {
            return false;
        };
        idx::copy(&mut out.gpu_uuid, &uuid);
        idx::copy(&mut out.gpu_name, &buf[0x56c..0x5ac]);
        idx::copy(&mut out.gpu_short_name, &buf[0x5ac..0x5ec]);
        out.chip_sub_rev = 0;
        out.internal_client = idx::u32(buf, 0x6c0);
        out.internal_subdevice = idx::u32(buf, 0x6c8);
        true
    }

    pub fn parse(buf: &[u8]) -> Option<Self> {
        let mut info = Self::empty();
        if Self::parse_into(buf, &mut info) {
            Some(info)
        } else {
            None
        }
    }
}

/// Classification of an RM ioctl escape when a live GSP-RM session is active.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GspEscapeRoute {
    LocalOnly,
    ForwardGsp,
    FreeRootBoth,
}

/// Decides whether an RM ioctl escape stays in CPU-RM (`ControlNode`) or forwards to GSP-RM.
pub fn classify_gsp_escape(escape: u32, top: &[u8]) -> GspEscapeRoute {
    match escape {
        0x29 if top.len() >= 0x10 => {
            let client = idx::u32(top, 0);
            let object = idx::u32(top, 8);
            if client != 0 && object == client {
                GspEscapeRoute::FreeRootBoth
            } else {
                GspEscapeRoute::ForwardGsp
            }
        }
        0x2a if top.len() >= 0x20 => {
            let cmd = idx::u32(top, 8);
            let cls = cmd >> 16;
            // In R620 (`g_subdevice_nvoc.c`), `0x20800110` (`GPU_GET_NAME_STRING`),
            // `0x20800111` (`GPU_GET_SHORT_NAME_STRING`), `0x20801701` (`MC_GET_ARCH_INFO`),
            // and `0x20801303` (`FB_GET_INFO_V2`) lack `RMCTRL_FLAGS_ROUTE_TO_PHYSICAL` (`0x40`)
            // and are serviced locally in CPU-RM from cached GSP static config and BAR/PCI facts (`resource.c:264`).
            // `0x00da` (`NV_SEMAPHORE_SURFACE`), `0x00de` (`RM_USER_SHARED_DATA`), and
            // `0x00fe` (`NV_MEMORY_MAPPER`) are CPU-RM-only objects.
            if cls == 0x0000
                || cls == 0x00da
                || cls == 0x00de
                || cls == 0x00fe
                || cls == 0xcb33
                || matches!(
                    cmd,
                    0x2080_0110 | 0x2080_0111 | 0x2080_1701 | 0x2080_1303 | 0x2080_3d07
                )
            {
                GspEscapeRoute::LocalOnly
            } else {
                GspEscapeRoute::ForwardGsp
            }
        }
        0x2b if top.len() >= 0x20 => {
            let class = idx::u32(top, 12);
            if matches!(
                class,
                0x0000
                    | 0x0041
                    | 0xcb33
                    | 0x00da
                    | 0x00de
                    | 0x00fe
                    | 0x003e
                    | 0x003f
                    | 0x0040
                    | 0x0070
                    | 0x0071
                    | 0x50a0
            ) {
                GspEscapeRoute::LocalOnly
            } else {
                GspEscapeRoute::ForwardGsp
            }
        }
        0x34 if top.len() >= 0x1c => GspEscapeRoute::ForwardGsp,
        0x41 if top.len() >= 0x38 => GspEscapeRoute::ForwardGsp,
        // Bare-metal GSP-RM uses split VAS management (`memNeedRpcAlloc == false`):
        // 0x57 (`MAP_MEMORY_DMA`) and 0x58 (`UNMAP_MEMORY_DMA`) run locally in CPU-RM.
        0x57 | 0x58 => GspEscapeRoute::LocalOnly,
        _ => GspEscapeRoute::LocalOnly,
    }
}

/// Computes the userspace parameter `(address, length)` to copy in `nv_rs_rmapi_prepare`.
pub fn gsp_prepare_params_range(
    escape: u32,
    top: &[u8],
    max_params: usize,
) -> Result<Option<(u64, usize)>, NvStatus> {
    if classify_gsp_escape(escape, top) != GspEscapeRoute::ForwardGsp {
        return Ok(None);
    }
    match escape {
        0x2a if top.len() >= 0x20 => {
            let addr = u64::from_le_bytes([
                top[16], top[17], top[18], top[19], top[20], top[21], top[22], top[23],
            ]);
            let len = idx::u32(top, 24) as usize;
            if (len != 0) != (addr != 0) || len > max_params {
                return Err(NvStatus::INVALID_ARGUMENT);
            }
            Ok(Some((addr, len)))
        }
        0x2b if top.len() >= 0x30 => {
            let addr = u64::from_le_bytes([
                top[16], top[17], top[18], top[19], top[20], top[21], top[22], top[23],
            ]);
            let len = idx::u32(top, 32) as usize;
            if addr == 0 {
                if len != 0 {
                    return Err(NvStatus::INVALID_ARGUMENT);
                }
                return Ok(Some((0, 0)));
            }
            if len == 0 {
                return Ok(None);
            }
            if len > max_params {
                return Err(NvStatus::INVALID_ARGUMENT);
            }
            Ok(Some((addr, len)))
        }
        _ => Ok(None),
    }
}

const MAX_SYSMEM_STALE_REQUESTS: usize = 8;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct StaleReplyRecord {
    active: bool,
    function: u32,
    start_seq: u32,
    next_cont_seq: u32,
    awaiting_cont: bool,
}

impl StaleReplyRecord {
    const fn empty() -> Self {
        Self {
            active: false,
            function: 0,
            start_seq: 0,
            next_cont_seq: 0,
            awaiting_cont: false,
        }
    }
}

/// Firmware queue protocol established on `SysmemGspQueue` TX/RX rings.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MsgqProtocol {
    None,
    R580,
    R620,
}

/// Live sysmem-backed GSP-RM message queue supporting BOTH R620 (`msgq` v2.0 + MCTP+NVDM)
/// and R580 (`SWAP_RX` = 1) protocols.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SysmemGspQueue {
    pub cmdq_off: usize,
    pub statq_off: usize,
    pub cmdq_count: u32,
    pub statq_count: u32,
    pub statq_entry_off: usize,
    pub statq_rx_hdr_off: usize,
    pub statq_swap_rx: bool,
    pub statq_linked: bool,
    pub cmdq_inited: bool,
    cmdq_proto: MsgqProtocol,
    statq_proto: MsgqProtocol,
    pub tx_write_ptr: u32,
    pub tx_read_ptr: u32,
    pub rx_write_ptr: u32,
    pub rx_read_ptr: u32,
    pub tx_seq: u32,
    pub rx_seq: u32,
    pub gmc_seq: u64,
    pub tx_broken: bool,
    pub rx_broken: bool,
    stale_requests: [StaleReplyRecord; MAX_SYSMEM_STALE_REQUESTS],
    stale_next: usize,
    evicted_cont_seqs: [Option<u32>; MAX_SYSMEM_STALE_REQUESTS],
    evicted_cont_next: usize,
}

impl SysmemGspQueue {
    pub const fn new() -> Self {
        Self {
            cmdq_off: GSP_CMDQ_OFFSET,
            statq_off: GSP_STATQ_OFFSET,
            cmdq_count: MSGQ_MSG_COUNT,
            statq_count: 0,
            statq_entry_off: MSGQ_ENTRY_OFF,
            statq_rx_hdr_off: MSGQ_RX_HDR_OFF,
            statq_swap_rx: true,
            statq_linked: false,
            cmdq_inited: false,
            cmdq_proto: MsgqProtocol::None,
            statq_proto: MsgqProtocol::None,
            tx_write_ptr: 0,
            tx_read_ptr: 0,
            rx_write_ptr: 0,
            rx_read_ptr: 0,
            tx_seq: 0,
            rx_seq: 0,
            gmc_seq: 0,
            tx_broken: false,
            rx_broken: false,
            stale_requests: [const { StaleReplyRecord::empty() }; MAX_SYSMEM_STALE_REQUESTS],
            stale_next: 0,
            evicted_cont_seqs: [None; MAX_SYSMEM_STALE_REQUESTS],
            evicted_cont_next: 0,
        }
    }

    pub fn reset_stale_replies(&mut self) {
        self.stale_next = 0;
        self.evicted_cont_next = 0;
        let mut i = 0usize;
        while i < MAX_SYSMEM_STALE_REQUESTS {
            self.stale_requests[i] = StaleReplyRecord::empty();
            self.evicted_cont_seqs[i] = None;
            i += 1;
        }
    }

    fn push_evicted_cont_seq(&mut self, seq: u32) {
        for slot in self.evicted_cont_seqs.iter() {
            if *slot == Some(seq) {
                return;
            }
        }
        for slot in self.evicted_cont_seqs.iter_mut() {
            if slot.is_none() {
                *slot = Some(seq);
                return;
            }
        }
        let idx = self.evicted_cont_next % MAX_SYSMEM_STALE_REQUESTS;
        self.evicted_cont_seqs[idx] = Some(seq);
        self.evicted_cont_next = idx.wrapping_add(1) % MAX_SYSMEM_STALE_REQUESTS;
    }

    fn clear_evicted_cont_seqs(&mut self) {
        self.evicted_cont_next = 0;
        for slot in self.evicted_cont_seqs.iter_mut() {
            *slot = None;
        }
    }

    pub fn record_stale_request(
        &mut self,
        function: u32,
        start_seq: u32,
        next_cont_seq: u32,
        awaiting_cont: bool,
    ) {
        let mut chosen = None;
        for step in 0..MAX_SYSMEM_STALE_REQUESTS {
            let idx = (self.stale_next.wrapping_add(step)) % MAX_SYSMEM_STALE_REQUESTS;
            if !self.stale_requests[idx].active {
                chosen = Some(idx);
                break;
            }
        }
        if chosen.is_none() {
            for step in 0..MAX_SYSMEM_STALE_REQUESTS {
                let idx = (self.stale_next.wrapping_add(step)) % MAX_SYSMEM_STALE_REQUESTS;
                if !self.stale_requests[idx].awaiting_cont {
                    chosen = Some(idx);
                    break;
                }
            }
        }
        let idx = chosen.unwrap_or(self.stale_next % MAX_SYSMEM_STALE_REQUESTS);
        let prev = self.stale_requests[idx];
        if prev.active && prev.awaiting_cont {
            self.push_evicted_cont_seq(prev.next_cont_seq);
        }
        self.stale_requests[idx] = StaleReplyRecord {
            active: true,
            function,
            start_seq,
            next_cont_seq,
            awaiting_cont,
        };
        self.stale_next = idx.wrapping_add(1) % MAX_SYSMEM_STALE_REQUESTS;
    }

    pub fn consume_stale_reply(&mut self, rpc: &RpcHeader, current_start_seq: u32) -> bool {
        if rpc.function == func::CONTINUATION_RECORD {
            for s in self.stale_requests.iter_mut() {
                if s.active && s.awaiting_cont && rpc.sequence == s.next_cont_seq {
                    s.next_cont_seq = s.next_cont_seq.wrapping_add(1);
                    return true;
                }
            }
            for slot in self.evicted_cont_seqs.iter_mut() {
                if *slot == Some(rpc.sequence) {
                    *slot = Some(rpc.sequence.wrapping_add(1));
                    return true;
                }
            }
            return false;
        }
        for s in self.stale_requests.iter_mut() {
            if s.active && s.awaiting_cont {
                s.active = false;
            }
        }
        for s in self.stale_requests.iter_mut() {
            if s.active
                && !s.awaiting_cont
                && s.function == rpc.function
                && s.start_seq == rpc.sequence
            {
                s.awaiting_cont = true;
                s.next_cont_seq = s.start_seq.wrapping_add(1);
                self.clear_evicted_cont_seqs();
                return true;
            }
        }
        let behind = current_start_seq.wrapping_sub(rpc.sequence);
        if behind != 0 && behind < 0x8000_0000 {
            self.clear_evicted_cont_seqs();
            self.push_evicted_cont_seq(rpc.sequence.wrapping_add(1));
            return true;
        }
        self.clear_evicted_cont_seqs();
        false
    }

    // ------------------------------------------------------------------------
    // R620 (`msgq` v2.0 + BAR0 head/tail registers + MCTP/NVDM)
    // ------------------------------------------------------------------------

    /// Initializes `cmdq`'s 32-byte `msgqTxHeader` v2.0 in `shared_mem` and writes
    /// `NV_PGSP_QUEUE_HEAD(0) = 0`, matching `msgqTxCreate` (`msgq.c:80`).
    ///
    /// Performs the device head reset MMIO write before committing zeroed host state or clearing
    /// quarantine flags. If the reset write fails, TX is quarantined (`tx_broken = true`) because
    /// the write may still have reached the device while host cursors remain at their prior values.
    pub fn init_cmdq_620(
        &mut self,
        shared_mem: &mut [u8],
        io: &mut impl RegisterIo,
    ) -> Result<(), NvStatus> {
        if shared_mem.len() < GSP_SHARED_QUEUE_BYTES_620 {
            return Err(NvStatus::INVALID_ARGUMENT);
        }
        if let Err(e) = io.write32(NV_PGSP_QUEUE_HEAD_0, 0) {
            self.tx_broken = true;
            return Err(e);
        }
        idx::zero(&mut shared_mem[self.cmdq_off..self.cmdq_off + MSG_PAGE_BYTES]);
        // `msgqTxHeader` v2.0 (`msgq_priv.h:82`):
        //   +0x00: u16 versionMajor = 2
        //   +0x02: u16 versionMinor = 0
        //   +0x04: u32 size = 0x40000
        //   +0x08: u32 msgSize = 0x1000
        //   +0x0c: u32 msgCount = 63
        //   +0x10: u32 entryOff = 0x1000
        //   +0x14..+0x20: reserved[3] = 0
        idx::put_u16(shared_mem, self.cmdq_off, MSGQ_VERSION_MAJOR_620);
        idx::put_u16(shared_mem, self.cmdq_off + 0x02, MSGQ_VERSION_MINOR_620);
        idx::put_u32(shared_mem, self.cmdq_off + 0x04, GSP_CMDQ_BYTES as u32);
        idx::put_u32(shared_mem, self.cmdq_off + 0x08, MSG_PAGE_BYTES as u32);
        idx::put_u32(shared_mem, self.cmdq_off + 0x0c, self.cmdq_count);
        idx::put_u32(shared_mem, self.cmdq_off + 0x10, MSGQ_ENTRY_OFF as u32);
        self.tx_write_ptr = 0;
        self.tx_read_ptr = 0;
        self.rx_write_ptr = 0;
        self.rx_read_ptr = 0;
        self.tx_seq = 0;
        self.rx_seq = 0;
        self.gmc_seq = 0;
        self.statq_linked = false;
        self.statq_swap_rx = false;
        self.cmdq_inited = true;
        self.cmdq_proto = MsgqProtocol::R620;
        self.statq_proto = MsgqProtocol::None;
        self.tx_broken = false;
        self.rx_broken = false;
        self.reset_stale_replies();
        Ok(())
    }

    /// Attempts to link to GSP's v2.0 status queue header at `statq + 0x00` (`msgqRxLink`),
    /// writing `NV_PGSP_MSGQ_TAIL(0) = 0` once valid. An already-established healthy link is
    /// preserved without rewinding cursors or rewriting the device tail.
    pub fn try_link_statq_620(
        &mut self,
        shared_mem: &[u8],
        io: &mut impl RegisterIo,
    ) -> Result<bool, NvStatus> {
        if self.rx_broken {
            return Err(NvStatus(0x2f));
        }
        if self.statq_linked {
            return if self.statq_proto == MsgqProtocol::R620 {
                Ok(true)
            } else {
                Err(NvStatus(0x40))
            };
        }
        if shared_mem.len() < GSP_SHARED_QUEUE_BYTES_620 {
            return Err(NvStatus::INVALID_ARGUMENT);
        }
        let base = self.statq_off;
        let ver_maj = idx::u16(shared_mem, base);
        let size = idx::u32(shared_mem, base + 0x04);
        let msg_size = idx::u32(shared_mem, base + 0x08);
        let msg_count = idx::u32(shared_mem, base + 0x0c);
        let entry_off = idx::u32(shared_mem, base + 0x10) as usize;
        if size == 0 || msg_size == 0 || msg_count == 0 {
            return Ok(false);
        }
        if ver_maj != MSGQ_VERSION_MAJOR_620
            || msg_size as usize != MSG_PAGE_BYTES
            || (size as usize) > GSP_STATQ_BYTES_620
            || (size as usize) < MSG_PAGE_BYTES
            || entry_off < 32
            || (entry_off & 3) != 0
            || entry_off > (size as usize) - MSG_PAGE_BYTES
            || msg_count != ((size as usize - entry_off) / MSG_PAGE_BYTES) as u32
        {
            return Err(NvStatus(0x25));
        }
        io.write32(NV_PGSP_MSGQ_TAIL_0, 0)?;
        self.statq_count = msg_count;
        self.statq_entry_off = entry_off;
        self.statq_swap_rx = false;
        self.statq_linked = true;
        self.statq_proto = MsgqProtocol::R620;
        self.rx_read_ptr = 0;
        self.rx_write_ptr = 0;
        Ok(true)
    }

    /// Reads `NV_PGSP_QUEUE_TAIL(0)` and returns free slots (`msgqTxGetFreeSpace`, `msgq.c:288`).
    fn cmdq_free_slots_620(&mut self, io: &mut impl RegisterIo) -> Result<u32, NvStatus> {
        let mut new_read = io.read32(NV_PGSP_CMDQ_TAIL_0)?;
        if self.tx_write_ptr.wrapping_sub(new_read) > self.cmdq_count {
            new_read = if new_read == 0
                && self.tx_write_ptr.wrapping_sub(self.tx_read_ptr) == self.cmdq_count
            {
                self.tx_write_ptr
            } else {
                self.tx_read_ptr
            };
        }
        self.tx_read_ptr = new_read;
        let used = self.tx_write_ptr.wrapping_sub(self.tx_read_ptr);
        let raw_free = self.cmdq_count.saturating_sub(used);
        if self.cmdq_count == 0 {
            return Ok(0);
        }
        // R620 `msgq` uses free-running `u32` counters with `slot = ptr % cmdq_count`.
        // When `cmdq_count` does not divide 2^32 (e.g. 63), `slot` jumps across the
        // `u32` wrap boundary; cap free space to the largest prefix whose mapped
        // slots are pairwise distinct and do not collide with any unread entry
        // `[tx_read_ptr..tx_write_ptr)`.
        if !self.cmdq_count.is_power_of_two()
            && (self.tx_read_ptr > self.tx_write_ptr
                || self.tx_write_ptr.checked_add(raw_free).is_none())
        {
            let mut safe = 0u32;
            while safe < raw_free {
                let w_slot = self.tx_write_ptr.wrapping_add(safe) % self.cmdq_count;
                let mut collides = false;
                let mut j = 0u32;
                while j < used {
                    let r_slot = self.tx_read_ptr.wrapping_add(j) % self.cmdq_count;
                    if w_slot == r_slot {
                        collides = true;
                        break;
                    }
                    j += 1;
                }
                if !collides {
                    let mut p = 0u32;
                    while p < safe {
                        let prev_slot = self.tx_write_ptr.wrapping_add(p) % self.cmdq_count;
                        if w_slot == prev_slot {
                            collides = true;
                            break;
                        }
                        p += 1;
                    }
                }
                if collides {
                    break;
                }
                safe += 1;
            }
            return Ok(safe);
        }
        Ok(raw_free)
    }

    #[inline(never)]
    fn advance_past_u32_wrap_620(
        &mut self,
        shared_mem: &mut [u8],
        io: &mut impl RegisterIo,
        mut free: u32,
        sync_write: &mut impl FnMut(),
    ) -> Result<bool, NvStatus> {
        if self.cmdq_count == 0 || self.cmdq_count.is_power_of_two() || self.tx_write_ptr == 0 {
            return Ok(false);
        }
        let max_pad_elems = (GSP_QUEUE_ELEM_SIZE_MAX_620 / MSG_PAGE_BYTES) as u32;
        let mut rem_to_wrap = 0u32.wrapping_sub(self.tx_write_ptr);
        if rem_to_wrap == 0 || rem_to_wrap > self.cmdq_count {
            return Ok(false);
        }
        let mut advanced = false;
        while rem_to_wrap > 0 && free > 0 {
            let chunk = rem_to_wrap.min(free).min(max_pad_elems);
            let pad_total = (chunk as usize - 1) * MSG_PAGE_BYTES + MSG_ELEM_HDR_620_NO_ENC;
            for i in 0..chunk {
                let slot = self.tx_write_ptr.wrapping_add(i) % self.cmdq_count;
                let dst_off = self.cmdq_off + MSGQ_ENTRY_OFF + (slot as usize) * MSG_PAGE_BYTES;
                idx::zero(&mut shared_mem[dst_off..dst_off + MSG_PAGE_BYTES]);
                if i == 0 {
                    idx::put_u32(shared_mem, dst_off, MCTP_MAGIC_SEEN);
                    idx::put_u32(shared_mem, dst_off + 0x04, pad_total as u32);
                    idx::put_u32(
                        shared_mem,
                        dst_off + 0x08,
                        mctp_create_transport_header(1, 1, 0, 0, 0),
                    );
                    idx::put_u32(
                        shared_mem,
                        dst_off + 0x0c,
                        mctp_create_nvdm_header(NVDM_TYPE_RM_RPC),
                    );
                }
            }
            sync_write();
            let new_head = self.tx_write_ptr.wrapping_add(chunk);
            if let Err(err) = io.write32(NV_PGSP_QUEUE_HEAD_0, new_head) {
                self.tx_broken = true;
                return Err(err);
            }
            self.tx_write_ptr = new_head;
            advanced = true;
            rem_to_wrap = 0u32.wrapping_sub(self.tx_write_ptr);
            if rem_to_wrap == 0 {
                break;
            }
            free = self.cmdq_free_slots_620(io)?;
        }
        Ok(advanced)
    }

    /// Reads `NV_PGSP_MSGQ_HEAD(0)` and returns available entries (`msgqRxGetReadAvailable`, `msgq.c:403`).
    fn statq_avail_620(&mut self, io: &mut impl RegisterIo) -> Result<u32, NvStatus> {
        let mut new_write = io.read32(NV_PGSP_MSGQ_HEAD_0)?;
        if new_write.wrapping_sub(self.rx_read_ptr) > self.statq_count {
            if new_write == 0
                && self.rx_write_ptr.wrapping_sub(self.rx_read_ptr) == self.statq_count
            {
                new_write = self.rx_read_ptr;
            } else {
                new_write = self.rx_write_ptr;
            }
        }
        self.rx_write_ptr = new_write;
        Ok(self.rx_write_ptr.wrapping_sub(self.rx_read_ptr))
    }

    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    fn send_nvdm_620_ranged_inner(
        &mut self,
        shared_mem: &mut [u8],
        scratch: &mut [u8],
        io: &mut impl RegisterIo,
        nvdm_type: u8,
        nvdm_payload: &[u8],
        mut sync_write_range: impl FnMut(usize, usize),
    ) -> Result<(), (NvStatus, bool)> {
        if !self.cmdq_inited
            || self.cmdq_proto != MsgqProtocol::R620
            || self.tx_broken
            || self.rx_broken
        {
            return Err((NvStatus(0x40), false));
        }
        if shared_mem.len() < GSP_SHARED_QUEUE_BYTES_620 {
            return Err((NvStatus::INVALID_ARGUMENT, false));
        }
        let total = MSG_ELEM_HDR_620_NO_ENC
            .checked_add(nvdm_payload.len())
            .ok_or((NvStatus::INVALID_ARGUMENT, false))?;
        if total > GSP_QUEUE_ELEM_SIZE_MAX_620 || total > scratch.len() {
            return Err((NvStatus::INVALID_ARGUMENT, false));
        }
        let n_elements = total.div_ceil(MSG_PAGE_BYTES) as u32;
        if n_elements == 0 {
            return Err((NvStatus(0x1a), false));
        }
        let mut free = self.cmdq_free_slots_620(io).map_err(|e| (e, false))?;
        if free < n_elements {
            let cmdq_sync_off = self.cmdq_off + MSGQ_ENTRY_OFF;
            let cmdq_sync_bytes = (self.cmdq_count as usize) * MSG_PAGE_BYTES;
            if !self.cmdq_count.is_power_of_two()
                && self.tx_write_ptr.checked_add(n_elements).is_none()
                && self
                    .advance_past_u32_wrap_620(shared_mem, io, free, &mut || {
                        sync_write_range(cmdq_sync_off, cmdq_sync_bytes);
                    })
                    .map_err(|e| (e, false))?
            {
                free = self.cmdq_free_slots_620(io).map_err(|e| (e, false))?;
            }
            if free < n_elements {
                return Err((NvStatus(0x1a), false)); // NV_ERR_BUSY_RETRY / INSUFFICIENT_RESOURCES
            }
        }

        idx::zero(&mut scratch[..MSG_ELEM_HDR_620_NO_ENC]);
        idx::put_u32(scratch, 0x00, MCTP_MAGIC);
        idx::put_u32(scratch, 0x04, total as u32);
        idx::put_u32(scratch, 0x08, mctp_create_transport_header(1, 1, 0, 0, 0));
        idx::put_u32(scratch, 0x0c, mctp_create_nvdm_header(nvdm_type));
        idx::put_u32(scratch, 0x10, nvdm_payload.len() as u32);
        idx::put_u32(scratch, 0x14, 0);
        idx::copy(&mut scratch[MSG_ELEM_HDR_620_NO_ENC..total], nvdm_payload);

        let base_off = self.cmdq_off + MSGQ_ENTRY_OFF;
        let mut rem = &scratch[..total];
        for i in 0..n_elements {
            let slot = self.tx_write_ptr.wrapping_add(i) % self.cmdq_count;
            let dst_off = base_off + (slot as usize) * MSG_PAGE_BYTES;
            let chunk = rem.len().min(MSG_PAGE_BYTES);
            idx::copy(&mut shared_mem[dst_off..dst_off + chunk], &rem[..chunk]);
            if chunk < MSG_PAGE_BYTES {
                idx::zero(&mut shared_mem[dst_off + chunk..dst_off + MSG_PAGE_BYTES]);
            }
            rem = &rem[chunk..];
        }
        // Build DMA sync ranges from the exact written slot mapping so non-power-of-two rings
        // crossing `u32::MAX -> 0` sync every written page (and ordinary ring wraps still emit
        // two contiguous ranges).
        let mut run_start = self.tx_write_ptr % self.cmdq_count;
        let mut run_len = 1u32;
        for i in 1..n_elements {
            let slot = self.tx_write_ptr.wrapping_add(i) % self.cmdq_count;
            if slot == run_start + run_len {
                run_len += 1;
            } else {
                sync_write_range(
                    base_off + (run_start as usize) * MSG_PAGE_BYTES,
                    (run_len as usize) * MSG_PAGE_BYTES,
                );
                run_start = slot;
                run_len = 1;
            }
        }
        sync_write_range(
            base_off + (run_start as usize) * MSG_PAGE_BYTES,
            (run_len as usize) * MSG_PAGE_BYTES,
        );

        let new_head = self.tx_write_ptr.wrapping_add(n_elements);
        if let Err(err) = io.write32(NV_PGSP_QUEUE_HEAD_0, new_head) {
            // Quarantine TX and conservatively report `published = true` because the head write
            // may have reached the device before returning an error.
            self.tx_broken = true;
            return Err((err, true));
        }
        self.tx_write_ptr = new_head;
        Ok(())
    }

    /// Sends one raw NVDM over MCTP frame (`nvdm_type`, `nvdm_payload`) in `shared_mem`,
    /// syncing only the exact written cmdq slot byte ranges via `sync_write_range`, and
    /// advances `NV_PGSP_QUEUE_HEAD(0)`.
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    pub fn send_nvdm_620_ranged(
        &mut self,
        shared_mem: &mut [u8],
        scratch: &mut [u8],
        io: &mut impl RegisterIo,
        nvdm_type: u8,
        nvdm_payload: &[u8],
        sync_write_range: impl FnMut(usize, usize),
    ) -> Result<(), NvStatus> {
        self.send_nvdm_620_ranged_inner(
            shared_mem,
            scratch,
            io,
            nvdm_type,
            nvdm_payload,
            sync_write_range,
        )
        .map_err(|(e, _)| e)
    }

    /// Sends one raw NVDM over MCTP frame (`nvdm_type`, `nvdm_payload`) in `shared_mem` and
    /// advances `NV_PGSP_QUEUE_HEAD(0)`. `nvdm_payload` is e.g. `RpcHeader + body` (for `0x25`)
    /// or `GmcApiHeader + body` (for `0x26`).
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    pub fn send_nvdm_620(
        &mut self,
        shared_mem: &mut [u8],
        scratch: &mut [u8],
        io: &mut impl RegisterIo,
        nvdm_type: u8,
        nvdm_payload: &[u8],
        mut sync_write: impl FnMut(),
    ) -> Result<(), NvStatus> {
        self.send_nvdm_620_ranged(shared_mem, scratch, io, nvdm_type, nvdm_payload, |_, _| {
            sync_write();
        })
    }

    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    fn send_rpc_one_620_ranged_inner(
        &mut self,
        shared_mem: &mut [u8],
        scratch: &mut [u8],
        nvdm_buf: &mut [u8],
        io: &mut impl RegisterIo,
        function: u32,
        payload: &[u8],
        gfid: u32,
        sync_write_range: impl FnMut(usize, usize),
    ) -> Result<u32, (NvStatus, bool)> {
        let total = RPC_HEADER_BYTES
            .checked_add(payload.len())
            .ok_or((NvStatus::INVALID_ARGUMENT, false))?;
        if total > nvdm_buf.len() {
            return Err((NvStatus::INVALID_ARGUMENT, false));
        }
        let seq = self.tx_seq;
        let rpc = RpcHeader::request(function, payload.len() as u32, seq, gfid);
        rpc.encode(&mut nvdm_buf[..RPC_HEADER_BYTES])
            .map_err(|_| (NvStatus::INVALID_ARGUMENT, false))?;
        idx::copy(&mut nvdm_buf[RPC_HEADER_BYTES..total], payload);
        self.send_nvdm_620_ranged_inner(
            shared_mem,
            scratch,
            io,
            NVDM_TYPE_RM_RPC,
            &nvdm_buf[..total],
            sync_write_range,
        )?;
        self.tx_seq = seq.wrapping_add(1);
        Ok(seq)
    }

    /// Sends one R620 `NVDM_TYPE_RM_RPC` (`0x25`) packet (`RpcHeader + payload`) with
    /// exact-range DMA syncs.
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    pub fn send_rpc_one_620_ranged(
        &mut self,
        shared_mem: &mut [u8],
        scratch: &mut [u8],
        nvdm_buf: &mut [u8],
        io: &mut impl RegisterIo,
        function: u32,
        payload: &[u8],
        gfid: u32,
        sync_write_range: impl FnMut(usize, usize),
    ) -> Result<u32, NvStatus> {
        self.send_rpc_one_620_ranged_inner(
            shared_mem,
            scratch,
            nvdm_buf,
            io,
            function,
            payload,
            gfid,
            sync_write_range,
        )
        .map_err(|(e, _)| e)
    }

    /// Sends one R620 `NVDM_TYPE_RM_RPC` (`0x25`) packet (`RpcHeader + payload`).
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    pub fn send_rpc_one_620(
        &mut self,
        shared_mem: &mut [u8],
        scratch: &mut [u8],
        nvdm_buf: &mut [u8],
        io: &mut impl RegisterIo,
        function: u32,
        payload: &[u8],
        gfid: u32,
        mut sync_write: impl FnMut(),
    ) -> Result<u32, NvStatus> {
        self.send_rpc_one_620_ranged(
            shared_mem,
            scratch,
            nvdm_buf,
            io,
            function,
            payload,
            gfid,
            |_, _| sync_write(),
        )
    }

    /// Sends an arbitrarily sized R620 `NVDM_TYPE_RM_RPC` (`0x25`) with exact-range DMA syncs.
    ///
    /// On error returns `(status, published)` where `published == true` means fragment 0 was or
    /// may have been published to the queue (conservatively including an uncertain fragment-0
    /// head-write failure). `published == false` means fragment 0 was not published, but does not
    /// guarantee TX remains usable: a pad-only head-write failure returns `false` while still
    /// quarantining TX (`tx_broken = true`).
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    pub fn send_rpc_fragmented_620_ranged(
        &mut self,
        shared_mem: &mut [u8],
        scratch: &mut [u8],
        nvdm_buf: &mut [u8],
        io: &mut impl RegisterIo,
        function: u32,
        payload: &[u8],
        gfid: u32,
        max_rpc_bytes: usize,
        mut sync_write_range: impl FnMut(usize, usize),
    ) -> Result<(u32, u32), (NvStatus, bool)> {
        if !self.cmdq_inited
            || self.cmdq_proto != MsgqProtocol::R620
            || self.tx_broken
            || self.rx_broken
        {
            return Err((NvStatus(0x40), false));
        }
        if shared_mem.len() < GSP_SHARED_QUEUE_BYTES_620 {
            return Err((NvStatus::INVALID_ARGUMENT, false));
        }
        let start_seq = self.tx_seq;
        let mut count_splitter =
            ContinuationSplitter::new(function, payload, start_seq, gfid, max_rpc_bytes)
                .map_err(|_| (NvStatus::INVALID_ARGUMENT, false))?;
        let mut total_pages = 0u32;
        while let Some((_, chunk)) = count_splitter.next_chunk() {
            let pkt_total = MSG_ELEM_HDR_620_NO_ENC + RPC_HEADER_BYTES + chunk.len();
            total_pages = total_pages.saturating_add(pkt_total.div_ceil(MSG_PAGE_BYTES) as u32);
        }
        if total_pages <= self.cmdq_count {
            let mut free = self.cmdq_free_slots_620(io).map_err(|e| (e, false))?;
            if free < total_pages {
                let cmdq_sync_off = self.cmdq_off + MSGQ_ENTRY_OFF;
                let cmdq_sync_bytes = (self.cmdq_count as usize) * MSG_PAGE_BYTES;
                if !self.cmdq_count.is_power_of_two()
                    && self.tx_write_ptr.checked_add(total_pages).is_none()
                    && self
                        .advance_past_u32_wrap_620(shared_mem, io, free, &mut || {
                            sync_write_range(cmdq_sync_off, cmdq_sync_bytes);
                        })
                        .map_err(|e| (e, false))?
                {
                    free = self.cmdq_free_slots_620(io).map_err(|e| (e, false))?;
                }
                if free < total_pages {
                    return Err((NvStatus(0x1a), false));
                }
            }
        }
        let mut splitter =
            ContinuationSplitter::new(function, payload, start_seq, gfid, max_rpc_bytes)
                .map_err(|_| (NvStatus::INVALID_ARGUMENT, false))?;
        let mut packets = 0u32;
        while let Some((hdr, chunk)) = splitter.next_chunk() {
            if let Err((e, published)) = self.send_rpc_one_620_ranged_inner(
                shared_mem,
                scratch,
                nvdm_buf,
                io,
                hdr.function,
                chunk,
                gfid,
                &mut sync_write_range,
            ) {
                if packets > 0 || published {
                    self.tx_broken = true;
                    return Err((e, true));
                }
                return Err((e, false));
            }
            packets += 1;
        }
        Ok((start_seq, packets))
    }

    /// Sends an arbitrarily sized R620 `NVDM_TYPE_RM_RPC` (`0x25`), fragmenting with
    /// `CONTINUATION_RECORD` (`0x47`) whenever payload exceeds `max_rpc_bytes`.
    ///
    /// On error returns `(status, published)` where `published == true` means fragment 0 was or
    /// may have been published to the queue (conservatively including an uncertain fragment-0
    /// head-write failure). `published == false` means fragment 0 was not published, but does not
    /// guarantee TX remains usable: a pad-only head-write failure returns `false` while still
    /// quarantining TX (`tx_broken = true`).
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    pub fn send_rpc_fragmented_620_tracked(
        &mut self,
        shared_mem: &mut [u8],
        scratch: &mut [u8],
        nvdm_buf: &mut [u8],
        io: &mut impl RegisterIo,
        function: u32,
        payload: &[u8],
        gfid: u32,
        max_rpc_bytes: usize,
        mut sync_write: impl FnMut(),
    ) -> Result<(u32, u32), (NvStatus, bool)> {
        self.send_rpc_fragmented_620_ranged(
            shared_mem,
            scratch,
            nvdm_buf,
            io,
            function,
            payload,
            gfid,
            max_rpc_bytes,
            |_, _| sync_write(),
        )
    }

    /// Sends an arbitrarily sized R620 `NVDM_TYPE_RM_RPC` (`0x25`), fragmenting with
    /// `CONTINUATION_RECORD` (`0x47`) whenever payload exceeds `max_rpc_bytes`.
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    pub fn send_rpc_fragmented_620(
        &mut self,
        shared_mem: &mut [u8],
        scratch: &mut [u8],
        nvdm_buf: &mut [u8],
        io: &mut impl RegisterIo,
        function: u32,
        payload: &[u8],
        gfid: u32,
        max_rpc_bytes: usize,
        sync_write: impl FnMut(),
    ) -> Result<(u32, u32), NvStatus> {
        self.send_rpc_fragmented_620_tracked(
            shared_mem,
            scratch,
            nvdm_buf,
            io,
            function,
            payload,
            gfid,
            max_rpc_bytes,
            sync_write,
        )
        .map_err(|(e, _)| e)
    }

    /// Sends one R620 `NVDM_TYPE_GMCAPI` (`0x26`) command (`GmcApiHeader + payload`).
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    pub fn send_gmcapi_620(
        &mut self,
        shared_mem: &mut [u8],
        scratch: &mut [u8],
        nvdm_buf: &mut [u8],
        io: &mut impl RegisterIo,
        command: u32,
        payload: &[u8],
        max_response_size: u32,
        sync_write: impl FnMut(),
    ) -> Result<u64, NvStatus> {
        let total = GMCAPI_HEADER_BYTES
            .checked_add(payload.len())
            .ok_or(NvStatus::INVALID_ARGUMENT)?;
        if total > nvdm_buf.len() {
            return Err(NvStatus::INVALID_ARGUMENT);
        }
        let seq = self.gmc_seq;
        let hdr = GmcApiHeader::request(command, payload.len() as u32, seq, max_response_size);
        hdr.encode(&mut nvdm_buf[..GMCAPI_HEADER_BYTES])
            .map_err(|_| NvStatus::INVALID_ARGUMENT)?;
        idx::copy(&mut nvdm_buf[GMCAPI_HEADER_BYTES..total], payload);
        self.send_nvdm_620(
            shared_mem,
            scratch,
            io,
            NVDM_TYPE_GMCAPI,
            &nvdm_buf[..total],
            sync_write,
        )?;
        self.gmc_seq = seq.wrapping_add(1);
        Ok(seq)
    }

    /// Polls `statq` in `shared_mem` for the next 620.73.04 MCTP+NVDM message
    /// (`GspMsgQueueReceiveStatus`, `message_queue_cpu.c:634`), syncing only the exact
    /// received slot byte ranges via `sync_read_range`.
    #[inline(never)]
    pub fn recv_one_620_ranged(
        &mut self,
        shared_mem: &mut [u8],
        scratch: &mut [u8],
        io: &mut impl RegisterIo,
        mut sync_read_range: impl FnMut(usize, usize),
        mut sync_write_page: impl FnMut(usize),
    ) -> Result<Option<(u8, usize)>, NvStatus> {
        if !self.statq_linked || self.statq_count == 0 {
            return Ok(None);
        }
        if self.statq_proto != MsgqProtocol::R620 {
            return Err(NvStatus(0x40));
        }
        if self.rx_broken {
            return Err(NvStatus(0x2f));
        }
        for _ignore in 0..16u32 {
            let avail = self.statq_avail_620(io)?;
            if avail == 0 {
                return Ok(None);
            }
            let first_slot = self.rx_read_ptr % self.statq_count;
            let first_off =
                self.statq_off + self.statq_entry_off + (first_slot as usize) * MSG_PAGE_BYTES;
            if first_off
                .checked_add(MSG_PAGE_BYTES)
                .is_none_or(|end| end > shared_mem.len())
            {
                self.rx_broken = true;
                return Err(NvStatus::INVALID_ARGUMENT);
            }
            sync_read_range(first_off, MSG_PAGE_BYTES);
            let mctp_magic = idx::u32(shared_mem, first_off);
            let mctp_payload_size = idx::u32(shared_mem, first_off + 0x04) as usize;
            let mctp_hdr = idx::u32(shared_mem, first_off + 0x08);
            let nvdm_hdr = idx::u32(shared_mem, first_off + 0x0c);
            let nvdm_size = idx::u32(shared_mem, first_off + 0x10) as usize;

            if !(MSG_ELEM_HDR_620_NO_ENC..=GSP_QUEUE_ELEM_SIZE_MAX_620).contains(&mctp_payload_size)
            {
                self.rx_broken = true;
                return Err(NvStatus(0x2f));
            }
            let n_elements = mctp_payload_size.div_ceil(MSG_PAGE_BYTES) as u32;
            if n_elements > self.statq_count {
                self.rx_broken = true;
                return Err(NvStatus(0x2f));
            }
            if n_elements > avail && self.statq_avail_620(io)? < n_elements {
                return Ok(None);
            }
            if mctp_magic == MCTP_MAGIC_SEEN {
                let new_read = self.rx_read_ptr.wrapping_add(n_elements);
                if let Err(err) = io.write32(NV_PGSP_MSGQ_TAIL_0, new_read) {
                    self.rx_broken = true;
                    return Err(err);
                }
                self.rx_read_ptr = new_read;
                continue;
            }
            if mctp_magic != MCTP_MAGIC
                || mctp_header_version(mctp_hdr) != MCTP_HEADER_VERSION_1 as u8
                || nvdm_header_vendor_id(nvdm_hdr) != MCTP_MSG_HEADER_VENDOR_ID_NV as u16
                || MSG_ELEM_HDR_620_NO_ENC + nvdm_size > mctp_payload_size
            {
                self.rx_broken = true;
                return Err(NvStatus(0x2f));
            }
            let Some(required_scratch) = (n_elements as usize).checked_mul(MSG_PAGE_BYTES) else {
                return Err(NV_ERR_BUFFER_TOO_SMALL);
            };
            if required_scratch > scratch.len() {
                return Err(NV_ERR_BUFFER_TOO_SMALL);
            }
            let first_copy = mctp_payload_size.min(MSG_PAGE_BYTES);
            idx::copy(
                &mut scratch[..first_copy],
                &shared_mem[first_off..first_off + first_copy],
            );
            for i in 1..n_elements {
                let slot = self.rx_read_ptr.wrapping_add(i) % self.statq_count;
                let src_off =
                    self.statq_off + self.statq_entry_off + (slot as usize) * MSG_PAGE_BYTES;
                if src_off
                    .checked_add(MSG_PAGE_BYTES)
                    .is_none_or(|end| end > shared_mem.len())
                {
                    self.rx_broken = true;
                    return Err(NvStatus::INVALID_ARGUMENT);
                }
                let dst_off = (i as usize) * MSG_PAGE_BYTES;
                let copy_len = mctp_payload_size
                    .saturating_sub(dst_off)
                    .min(MSG_PAGE_BYTES);
                sync_read_range(src_off, copy_len);
                idx::copy(
                    &mut scratch[dst_off..dst_off + copy_len],
                    &shared_mem[src_off..src_off + copy_len],
                );
            }

            // Mark message seen (`MCTP_MAGIC_SEEN`) and advance RX tail (`message_queue_cpu.c:775,814`).
            // If the MMIO tail update fails, enter fail-closed `rx_broken` without advancing
            // `rx_read_ptr` so the caller never silently loses the record or skips it on retry.
            idx::put_u32(shared_mem, first_off, MCTP_MAGIC_SEEN);
            sync_write_page(first_off);
            let new_read = self.rx_read_ptr.wrapping_add(n_elements);
            if let Err(err) = io.write32(NV_PGSP_MSGQ_TAIL_0, new_read) {
                self.rx_broken = true;
                return Err(err);
            }
            self.rx_read_ptr = new_read;
            let nvdm_type = nvdm_header_type(nvdm_hdr);
            return Ok(Some((nvdm_type, nvdm_size)));
        }
        // Per-call SEEN-skip budget (16 records) exhausted; return retryable `Ok(None)` without
        // poisoning the queue so a valid 17th record is received cleanly on the next poll.
        Ok(None)
    }

    /// Polls `statq` in `shared_mem` for the next 620.73.04 MCTP+NVDM message
    /// (`GspMsgQueueReceiveStatus`, `message_queue_cpu.c:634`).
    ///
    /// On success returns `Some((nvdm_type, nvdm_payload_len))` where the payload sits in
    /// `scratch[MSG_ELEM_HDR_620_NO_ENC .. MSG_ELEM_HDR_620_NO_ENC + nvdm_payload_len]`.
    #[inline(never)]
    pub fn recv_one_620(
        &mut self,
        shared_mem: &mut [u8],
        scratch: &mut [u8],
        io: &mut impl RegisterIo,
        mut sync_read: impl FnMut(),
        sync_write_page: impl FnMut(usize),
    ) -> Result<Option<(u8, usize)>, NvStatus> {
        self.recv_one_620_ranged(shared_mem, scratch, io, |_, _| sync_read(), sync_write_page)
    }

    // ------------------------------------------------------------------------
    // R580 legacy (`SWAP_RX = 1`) — preserved for backwards compatibility
    // ------------------------------------------------------------------------

    pub fn init_cmdq(&mut self, shared_mem: &mut [u8]) -> Result<(), NvStatus> {
        if shared_mem.len() < GSP_SHARED_QUEUE_BYTES {
            return Err(NvStatus::INVALID_ARGUMENT);
        }
        idx::zero(&mut shared_mem[self.cmdq_off..self.cmdq_off + MSG_PAGE_BYTES]);
        idx::put_u32(shared_mem, self.cmdq_off, 0);
        idx::put_u32(shared_mem, self.cmdq_off + 0x04, GSP_CMDQ_BYTES as u32);
        idx::put_u32(shared_mem, self.cmdq_off + 0x08, MSG_PAGE_BYTES as u32);
        idx::put_u32(shared_mem, self.cmdq_off + 0x0c, self.cmdq_count);
        idx::put_u32(shared_mem, self.cmdq_off + 0x10, 0);
        idx::put_u32(shared_mem, self.cmdq_off + 0x14, MSGQ_FLAGS_SWAP_RX);
        idx::put_u32(shared_mem, self.cmdq_off + 0x18, MSGQ_RX_HDR_OFF as u32);
        idx::put_u32(shared_mem, self.cmdq_off + 0x1c, MSGQ_ENTRY_OFF as u32);
        idx::put_u32(shared_mem, self.cmdq_off + MSGQ_RX_HDR_OFF, 0);
        self.tx_write_ptr = 0;
        self.rx_read_ptr = 0;
        self.tx_seq = 0;
        self.rx_seq = 0;
        self.statq_linked = false;
        self.statq_swap_rx = true;
        self.cmdq_inited = true;
        self.cmdq_proto = MsgqProtocol::R580;
        self.statq_proto = MsgqProtocol::None;
        self.tx_broken = false;
        self.rx_broken = false;
        self.reset_stale_replies();
        Ok(())
    }

    pub fn try_link_statq(&mut self, shared_mem: &[u8]) -> Result<bool, NvStatus> {
        if self.rx_broken {
            return Err(NvStatus(0x2f));
        }
        if self.statq_linked {
            return if self.statq_proto == MsgqProtocol::R580 {
                Ok(true)
            } else {
                Err(NvStatus(0x40))
            };
        }
        if shared_mem.len() < GSP_SHARED_QUEUE_BYTES {
            return Err(NvStatus::INVALID_ARGUMENT);
        }
        let base = self.statq_off;
        let version = idx::u32(shared_mem, base);
        let size = idx::u32(shared_mem, base + 0x04);
        let msg_size = idx::u32(shared_mem, base + 0x08);
        let msg_count = idx::u32(shared_mem, base + 0x0c);
        let flags = idx::u32(shared_mem, base + 0x14);
        let rx_hdr_off = idx::u32(shared_mem, base + 0x18) as usize;
        let entry_off = idx::u32(shared_mem, base + 0x1c) as usize;
        if size == 0 || msg_size == 0 || msg_count == 0 {
            return Ok(false);
        }
        if version != 0
            || msg_size as usize != MSG_PAGE_BYTES
            || (size as usize) > GSP_STATQ_BYTES
            || entry_off < MSG_PAGE_BYTES
            || entry_off + (msg_count as usize) * MSG_PAGE_BYTES > (size as usize)
        {
            return Err(NvStatus(0x25));
        }
        self.statq_count = msg_count;
        self.statq_entry_off = entry_off;
        self.statq_rx_hdr_off = if rx_hdr_off >= 0x20 && rx_hdr_off + 4 <= MSG_PAGE_BYTES {
            rx_hdr_off
        } else {
            MSGQ_RX_HDR_OFF
        };
        self.statq_swap_rx = (flags & MSGQ_FLAGS_SWAP_RX) != 0;
        self.statq_linked = true;
        self.statq_proto = MsgqProtocol::R580;
        Ok(true)
    }

    fn cmdq_read_ptr(&self, shared_mem: &[u8]) -> u32 {
        if !self.statq_linked {
            0
        } else if self.statq_swap_rx {
            idx::u32(shared_mem, self.statq_off + self.statq_rx_hdr_off) % self.cmdq_count
        } else {
            idx::u32(shared_mem, self.cmdq_off + MSGQ_RX_HDR_OFF) % self.cmdq_count
        }
    }

    fn cmdq_free_slots(&self, shared_mem: &[u8]) -> u32 {
        let r = self.cmdq_read_ptr(shared_mem);
        let used = (self.tx_write_ptr + self.cmdq_count - r) % self.cmdq_count;
        self.cmdq_count.saturating_sub(1 + used)
    }

    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    pub fn send_one_580_tracked(
        &mut self,
        shared_mem: &mut [u8],
        scratch: &mut [u8],
        function: u32,
        payload: &[u8],
        gfid: u32,
        mut ring_doorbell: impl FnMut() -> Result<(), NvStatus>,
        mut sync_write: impl FnMut(),
    ) -> Result<u32, (NvStatus, bool)> {
        if !self.cmdq_inited
            || self.cmdq_proto != MsgqProtocol::R580
            || self.tx_broken
            || self.rx_broken
        {
            return Err((NvStatus(0x40), false));
        }
        if shared_mem.len() < GSP_SHARED_QUEUE_BYTES {
            return Err((NvStatus::INVALID_ARGUMENT, false));
        }
        let seq = self.tx_seq;
        let rpc = RpcHeader::request(function, payload.len() as u32, seq, gfid);
        let (total_len, elem_count) = pack_message(scratch, seq, &rpc, payload)
            .map_err(|_| (NvStatus::INVALID_ARGUMENT, false))?;
        if elem_count == 0 || self.cmdq_free_slots(shared_mem) < elem_count {
            return Err((NvStatus(0x1a), false));
        }
        let mut rem = &scratch[..total_len];
        let mut slot = self.tx_write_ptr % self.cmdq_count;
        while !rem.is_empty() {
            let dst_off = self.cmdq_off + MSGQ_ENTRY_OFF + (slot as usize) * MSG_PAGE_BYTES;
            let chunk = rem.len().min(MSG_PAGE_BYTES);
            idx::copy(&mut shared_mem[dst_off..dst_off + chunk], &rem[..chunk]);
            if chunk < MSG_PAGE_BYTES {
                idx::zero(&mut shared_mem[dst_off + chunk..dst_off + MSG_PAGE_BYTES]);
            }
            rem = &rem[chunk..];
            slot = (slot + 1) % self.cmdq_count;
        }
        sync_write();
        idx::put_u32(shared_mem, self.cmdq_off + 0x10, slot);
        sync_write();
        self.tx_write_ptr = slot;
        self.tx_seq = seq.wrapping_add(1);
        if let Err(e) = ring_doorbell() {
            return Err((e, true));
        }
        Ok(seq)
    }

    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    pub fn send_one_580(
        &mut self,
        shared_mem: &mut [u8],
        scratch: &mut [u8],
        function: u32,
        payload: &[u8],
        gfid: u32,
        ring_doorbell: impl FnMut() -> Result<(), NvStatus>,
        sync_write: impl FnMut(),
    ) -> Result<u32, NvStatus> {
        self.send_one_580_tracked(
            shared_mem,
            scratch,
            function,
            payload,
            gfid,
            ring_doorbell,
            sync_write,
        )
        .map_err(|(e, _)| e)
    }

    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    pub fn send_fragmented_580_tracked(
        &mut self,
        shared_mem: &mut [u8],
        scratch: &mut [u8],
        function: u32,
        payload: &[u8],
        gfid: u32,
        max_rpc_bytes: usize,
        mut ring_doorbell: impl FnMut() -> Result<(), NvStatus>,
        mut sync_write: impl FnMut(),
    ) -> Result<(u32, u32), (NvStatus, bool)> {
        if !self.cmdq_inited
            || self.cmdq_proto != MsgqProtocol::R580
            || self.tx_broken
            || self.rx_broken
        {
            return Err((NvStatus(0x40), false));
        }
        if shared_mem.len() < GSP_SHARED_QUEUE_BYTES {
            return Err((NvStatus::INVALID_ARGUMENT, false));
        }
        let start_seq = self.tx_seq;
        let mut count_splitter =
            ContinuationSplitter::new(function, payload, start_seq, gfid, max_rpc_bytes)
                .map_err(|_| (NvStatus::INVALID_ARGUMENT, false))?;
        let mut total_pages = 0u32;
        let mut total_packets = 0u32;
        while let Some((_, chunk)) = count_splitter.next_chunk() {
            let pkt_total = MSG_ELEM_HEADER_BYTES + RPC_HEADER_BYTES + chunk.len();
            total_pages = total_pages.saturating_add(pkt_total.div_ceil(MSG_PAGE_BYTES) as u32);
            total_packets = total_packets.saturating_add(1);
        }
        if total_pages <= self.cmdq_count.saturating_sub(1)
            && self.cmdq_free_slots(shared_mem) < total_pages
        {
            return Err((NvStatus(0x1a), false));
        }
        let mut splitter =
            ContinuationSplitter::new(function, payload, start_seq, gfid, max_rpc_bytes)
                .map_err(|_| (NvStatus::INVALID_ARGUMENT, false))?;
        let mut packets = 0u32;
        while let Some((hdr, chunk)) = splitter.next_chunk() {
            match self.send_one_580_tracked(
                shared_mem,
                scratch,
                hdr.function,
                chunk,
                gfid,
                &mut ring_doorbell,
                &mut sync_write,
            ) {
                Ok(_) => {}
                Err((e, published)) => {
                    if packets > 0 || (published && total_packets > 1) {
                        self.tx_broken = true;
                        return Err((e, true));
                    }
                    return Err((e, published));
                }
            }
            packets += 1;
        }
        Ok((start_seq, packets))
    }

    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    pub fn send_fragmented_580(
        &mut self,
        shared_mem: &mut [u8],
        scratch: &mut [u8],
        function: u32,
        payload: &[u8],
        gfid: u32,
        max_rpc_bytes: usize,
        ring_doorbell: impl FnMut() -> Result<(), NvStatus>,
        sync_write: impl FnMut(),
    ) -> Result<(u32, u32), NvStatus> {
        self.send_fragmented_580_tracked(
            shared_mem,
            scratch,
            function,
            payload,
            gfid,
            max_rpc_bytes,
            ring_doorbell,
            sync_write,
        )
        .map_err(|(e, _)| e)
    }

    #[inline(never)]
    pub fn recv_one_580(
        &mut self,
        shared_mem: &mut [u8],
        scratch: &mut [u8],
        mut sync_read: impl FnMut(),
        mut sync_write_at: impl FnMut(usize),
    ) -> Result<Option<(u32, RpcHeader, usize)>, NvStatus> {
        if !self.statq_linked || self.statq_count == 0 {
            return Ok(None);
        }
        if self.statq_proto != MsgqProtocol::R580 {
            return Err(NvStatus(0x40));
        }
        if self.rx_broken {
            return Err(NvStatus(0x2f));
        }
        let read_ptr_off = if self.statq_swap_rx {
            self.cmdq_off.checked_add(MSGQ_RX_HDR_OFF)
        } else {
            self.statq_off.checked_add(self.statq_rx_hdr_off)
        };
        let Some(read_ptr_off) = read_ptr_off else {
            return Err(NvStatus::INVALID_ARGUMENT);
        };
        if self
            .statq_off
            .checked_add(0x14)
            .is_none_or(|end| end > shared_mem.len())
            || read_ptr_off
                .checked_add(4)
                .is_none_or(|end| end > shared_mem.len())
        {
            return Err(NvStatus::INVALID_ARGUMENT);
        }
        sync_read();
        let w = idx::u32(shared_mem, self.statq_off + 0x10) % self.statq_count;
        let pending = (w + self.statq_count - self.rx_read_ptr) % self.statq_count;
        if pending == 0 {
            return Ok(None);
        }
        let first_off =
            self.statq_off + self.statq_entry_off + (self.rx_read_ptr as usize) * MSG_PAGE_BYTES;
        if first_off
            .checked_add(MSG_PAGE_BYTES)
            .is_none_or(|end| end > shared_mem.len())
        {
            self.rx_broken = true;
            return Err(NvStatus::INVALID_ARGUMENT);
        }
        let elem_count = idx::u32(shared_mem, first_off + 0x28);
        if elem_count == 0 || elem_count > pending {
            self.rx_broken = true;
            return Err(NvStatus(0x2f));
        }
        let Some(frame_bytes) = (elem_count as usize).checked_mul(MSG_PAGE_BYTES) else {
            self.rx_broken = true;
            return Err(NvStatus(0x2f));
        };
        // Validate the fixed R580 RPC header and declared length consistency from the first page
        // before checking scratch capacity so malformed multi-page headers fail closed immediately
        // instead of returning a retryable `NV_ERR_BUFFER_TOO_SMALL`.
        let Ok(rpc_hdr) = RpcHeader::decode(
            &shared_mem[first_off + MSG_ELEM_HEADER_BYTES
                ..first_off + MSG_ELEM_HEADER_BYTES + RPC_HEADER_BYTES],
        ) else {
            self.rx_broken = true;
            return Err(NvStatus(0x2f));
        };
        let rpc_len = rpc_hdr.length as usize;
        let Some(total) = MSG_ELEM_HEADER_BYTES.checked_add(rpc_len) else {
            self.rx_broken = true;
            return Err(NvStatus(0x2f));
        };
        if !(RPC_HEADER_BYTES..=RPC_MAX_LENGTH).contains(&rpc_len) || total > frame_bytes {
            self.rx_broken = true;
            return Err(NvStatus(0x2f));
        }
        if frame_bytes > scratch.len() {
            return Err(NV_ERR_BUFFER_TOO_SMALL);
        }
        idx::copy(
            &mut scratch[..MSG_PAGE_BYTES],
            &shared_mem[first_off..first_off + MSG_PAGE_BYTES],
        );
        for i in 1..(elem_count as usize) {
            let slot = (self.rx_read_ptr + i as u32) % self.statq_count;
            let src_off = self.statq_off + self.statq_entry_off + (slot as usize) * MSG_PAGE_BYTES;
            if src_off
                .checked_add(MSG_PAGE_BYTES)
                .is_none_or(|end| end > shared_mem.len())
            {
                self.rx_broken = true;
                return Err(NvStatus::INVALID_ARGUMENT);
            }
            let dst_off = i * MSG_PAGE_BYTES;
            idx::copy(
                &mut scratch[dst_off..dst_off + MSG_PAGE_BYTES],
                &shared_mem[src_off..src_off + MSG_PAGE_BYTES],
            );
        }
        let (seq, rpc, payload) = match unpack_message(&scratch[..frame_bytes]) {
            Ok(v) => v,
            Err(_) => {
                self.rx_broken = true;
                return Err(NvStatus(0x2f));
            }
        };
        let payload_len = payload.len();
        let new_read = (self.rx_read_ptr + elem_count) % self.statq_count;
        idx::put_u32(shared_mem, read_ptr_off, new_read);
        sync_write_at(read_ptr_off);
        self.rx_read_ptr = new_read;
        self.rx_seq = seq.wrapping_add(1);
        Ok(Some((seq, rpc, payload_len)))
    }
}

impl Default for SysmemGspQueue {
    fn default() -> Self {
        Self::new()
    }
}

/// Populates the 4 KiB `RMARGS` (`GSP_ARGUMENTS_CACHED`) page for 620.73.04 (`sizeof = 200`,
/// verified directly against `gsp_init_args.h` + `kgspPopulateGspRmInitArgs_IMPL`).
#[allow(clippy::too_many_arguments)]
pub fn write_gsp_rm_init_args_620(
    out_page: &mut [u8],
    shared_mem_phys_addr: u64,
    page_table_entry_count: u32,
    cmd_queue_offset: u64,
    stat_queue_offset: u64,
    rm_state_monitor_pa: u64,
    rm_state_monitor_size: u64,
    bindata_radix3_pa: u64,
    bindata_size: u64,
) -> Result<(), NvStatus> {
    if out_page.len() < GSP_ARGUMENTS_CACHED_BYTES_620 {
        return Err(NvStatus::INVALID_ARGUMENT);
    }
    idx::zero(out_page);
    idx::put_u32(out_page, 0x00, GSP_ARGUMENTS_MAGIC_VALUE);
    idx::put_u16(out_page, 0x04, GSP_ARGUMENTS_CACHED_BYTES_620 as u16);
    idx::put_u64(out_page, 0x08, GSP_ARGUMENTS_FLAG_STACK_IN_DMEM);
    // MESSAGE_QUEUE_INIT_ARGUMENTS at +0x10 (64 bytes):
    idx::put_u64(out_page, 0x10, 0); // flags = 0 (unencrypted)
    idx::put_u64(out_page, 0x18, shared_mem_phys_addr);
    idx::put_u64(out_page, 0x20, cmd_queue_offset);
    idx::put_u64(out_page, 0x28, stat_queue_offset);
    idx::put_u32(out_page, 0x30, MSG_ELEM_HDR_620_NO_ENC as u32);
    idx::put_u32(out_page, 0x34, MSG_PAGE_BYTES as u32);
    idx::put_u32(out_page, 0x38, GSP_QUEUE_ELEM_SIZE_MAX_620 as u32);
    idx::put_u32(out_page, 0x3c, 4); // queueHeaderAlign
    idx::put_u32(out_page, 0x40, 12); // queueElementAlign = RM_PAGE_SHIFT
    idx::put_u32(out_page, 0x44, page_table_entry_count);
    // rmStateMonitorBufferArgs at +0x88 (136)
    idx::put_u64(out_page, 0x88, rm_state_monitor_pa);
    idx::put_u64(out_page, 0x90, rm_state_monitor_size);
    // bindataArgs at +0x98 (152)
    idx::put_u64(out_page, 0x98, bindata_radix3_pa);
    idx::put_u64(out_page, 0xa0, bindata_size);
    Ok(())
}

/// Populates the 4 KiB `RMARGS` (`GSP_ARGUMENTS_CACHED`) page for 580.178.04.
pub fn write_gsp_rm_init_args(
    out_page: &mut [u8],
    shared_mem_phys_addr: u64,
    page_table_entry_count: u32,
    cmd_queue_offset: u64,
    stat_queue_offset: u64,
) -> Result<(), NvStatus> {
    if out_page.len() < 0x60 {
        return Err(NvStatus::INVALID_ARGUMENT);
    }
    idx::zero(out_page);
    idx::put_u64(out_page, 0x00, shared_mem_phys_addr);
    idx::put_u32(out_page, 0x08, page_table_entry_count);
    idx::put_u64(out_page, 0x10, cmd_queue_offset);
    idx::put_u64(out_page, 0x18, stat_queue_offset);
    out_page[0x30] = 1;
    Ok(())
}

/// Populates page 0 of a contiguous LIBOS log buffer (`LOGINIT`, `LOGINTR`, `LOGRM`, ...):
/// - `+0x00..+0x08`: `0u64` (initial `put` pointer)
/// - `+0x08 + i*8`: `base_dma + i * 0x1000` (so `pTaskLogBuffer[1] == base_dma`, matching
///   both 580 `_setupLogBufferBaremetal` and 620 `kernel_gsp.c:4661`!)
pub fn init_libos_log_page_table(
    page0: &mut [u8],
    base_dma: u64,
    log_bytes: usize,
) -> Result<(), NvStatus> {
    let num_pages = log_bytes.div_ceil(MSG_PAGE_BYTES);
    let table_end = 8usize
        .checked_add(num_pages.checked_mul(8).ok_or(NvStatus::INVALID_ARGUMENT)?)
        .ok_or(NvStatus::INVALID_ARGUMENT)?;
    if page0.len() < MSG_PAGE_BYTES || table_end > MSG_PAGE_BYTES || num_pages == 0 {
        return Err(NvStatus::INVALID_ARGUMENT);
    }
    idx::zero(&mut page0[..MSG_PAGE_BYTES]);
    let mut i = 0usize;
    while i < num_pages {
        idx::put_u64(
            page0,
            8 + i * 8,
            base_dma.wrapping_add((i as u64) * (MSG_PAGE_BYTES as u64)),
        );
        i += 1;
    }
    Ok(())
}

/// Populates the 4 KiB `LibosMemoryRegionInitArgument[]` page for 620.73.04 LIBOS3
/// (`LOGINIT`, `LOGINTR`, `LOGRM`, `LOGMNOC`, `LOGDBG`, `LOGROOT`, `LOGRMON`, `LOGKRNL`, `RMARGS`, `OOMRPT`, 0).
#[allow(clippy::too_many_arguments)]
pub fn write_libos_init_args_v3_620(
    out_page: &mut [u8],
    loginit_dma: u64,
    logintr_dma: u64,
    logrm_dma: u64,
    logmnoc_dma: u64,
    logdbg_dma: u64,
    logroot_dma: u64,
    logrmon_dma: u64,
    logkrnl_dma: u64,
    rmargs_dma: u64,
    oom_report_dma: u64,
) -> Result<(), NvStatus> {
    if out_page.len() < 11 * 32 {
        return Err(NvStatus::INVALID_ARGUMENT);
    }
    idx::zero(out_page);
    let log_sz = LIBOS_LOG_BUFFER_BYTES as u64;
    let entries = [
        // LOGINIT MUST be first (`kernel_gsp.c:8342`)
        LibosMemoryRegionInitArgument::new(
            *b"LOGINIT\0",
            loginit_dma,
            log_sz,
            LibosMemoryRegionKind::Contiguous,
            LibosMemoryRegionLoc::Sysmem,
        ),
        LibosMemoryRegionInitArgument::new(
            *b"LOGINTR\0",
            logintr_dma,
            log_sz,
            LibosMemoryRegionKind::Contiguous,
            LibosMemoryRegionLoc::Sysmem,
        ),
        LibosMemoryRegionInitArgument::new(
            *b"LOGRM\0\0\0",
            logrm_dma,
            log_sz,
            LibosMemoryRegionKind::Contiguous,
            LibosMemoryRegionLoc::Sysmem,
        ),
        LibosMemoryRegionInitArgument::new(
            *b"LOGMNOC\0",
            logmnoc_dma,
            log_sz,
            LibosMemoryRegionKind::Contiguous,
            LibosMemoryRegionLoc::Sysmem,
        ),
        LibosMemoryRegionInitArgument::new(
            *b"LOGDBG\0\0",
            logdbg_dma,
            log_sz,
            LibosMemoryRegionKind::Contiguous,
            LibosMemoryRegionLoc::Sysmem,
        ),
        LibosMemoryRegionInitArgument::new(
            *b"LOGROOT\0",
            logroot_dma,
            LIBOS3_SMALL_LOG_BYTES as u64,
            LibosMemoryRegionKind::Contiguous,
            LibosMemoryRegionLoc::Sysmem,
        ),
        LibosMemoryRegionInitArgument::new(
            *b"LOGRMON\0",
            logrmon_dma,
            LIBOS3_SMALL_LOG_BYTES as u64,
            LibosMemoryRegionKind::Contiguous,
            LibosMemoryRegionLoc::Sysmem,
        ),
        LibosMemoryRegionInitArgument::new(
            *b"LOGKRNL\0",
            logkrnl_dma,
            log_sz,
            LibosMemoryRegionKind::Contiguous,
            LibosMemoryRegionLoc::Sysmem,
        ),
        LibosMemoryRegionInitArgument::new(
            *b"RMARGS\0\0",
            rmargs_dma,
            MSG_PAGE_BYTES as u64,
            LibosMemoryRegionKind::Contiguous,
            LibosMemoryRegionLoc::Sysmem,
        ),
        LibosMemoryRegionInitArgument::new(
            *b"OOMRPT\0\0",
            oom_report_dma,
            GSP_OOM_REPORT_BYTES as u64,
            LibosMemoryRegionKind::Contiguous,
            LibosMemoryRegionLoc::Sysmem,
        ),
    ];
    for (idx, e) in entries.iter().enumerate() {
        let base = idx * 32;
        idx::put_u64(out_page, base, e.id8);
        idx::put_u64(out_page, base + 0x08, e.pa);
        idx::put_u64(out_page, base + 0x10, e.size);
        out_page[base + 0x18] = e.kind;
        out_page[base + 0x19] = e.loc;
    }
    Ok(())
}

/// Populates the 4 KiB `LibosMemoryRegionInitArgument[]` page for 580 LIBOS3 (`GA10x`/`AD10x`).
#[allow(clippy::too_many_arguments)]
pub fn write_libos_init_args_v3(
    out_page: &mut [u8],
    logintr_dma: u64,
    logrm_dma: u64,
    logmnoc_dma: u64,
    logdbg_dma: u64,
    logroot_dma: u64,
    loginit_dma: u64,
    logkrnl_dma: u64,
    rmargs_dma: u64,
) -> Result<(), NvStatus> {
    if out_page.len() < 9 * 32 {
        return Err(NvStatus::INVALID_ARGUMENT);
    }
    idx::zero(out_page);
    let log_sz = LIBOS_LOG_BUFFER_BYTES as u64;
    let entries = [
        LibosMemoryRegionInitArgument::new(
            *b"LOGINTR\0",
            logintr_dma,
            log_sz,
            LibosMemoryRegionKind::Contiguous,
            LibosMemoryRegionLoc::Sysmem,
        ),
        LibosMemoryRegionInitArgument::new(
            *b"LOGRM\0\0\0",
            logrm_dma,
            log_sz,
            LibosMemoryRegionKind::Contiguous,
            LibosMemoryRegionLoc::Sysmem,
        ),
        LibosMemoryRegionInitArgument::new(
            *b"LOGMNOC\0",
            logmnoc_dma,
            log_sz,
            LibosMemoryRegionKind::Contiguous,
            LibosMemoryRegionLoc::Sysmem,
        ),
        LibosMemoryRegionInitArgument::new(
            *b"LOGDBG\0\0",
            logdbg_dma,
            log_sz,
            LibosMemoryRegionKind::Contiguous,
            LibosMemoryRegionLoc::Sysmem,
        ),
        LibosMemoryRegionInitArgument::new(
            *b"LOGROOT\0",
            logroot_dma,
            log_sz,
            LibosMemoryRegionKind::Contiguous,
            LibosMemoryRegionLoc::Sysmem,
        ),
        LibosMemoryRegionInitArgument::new(
            *b"LOGINIT\0",
            loginit_dma,
            LIBOS3_LOGINIT_BYTES as u64,
            LibosMemoryRegionKind::Contiguous,
            LibosMemoryRegionLoc::Sysmem,
        ),
        LibosMemoryRegionInitArgument::new(
            *b"LOGKRNL\0",
            logkrnl_dma,
            log_sz,
            LibosMemoryRegionKind::Contiguous,
            LibosMemoryRegionLoc::Sysmem,
        ),
        LibosMemoryRegionInitArgument::new(
            *b"RMARGS\0\0",
            rmargs_dma,
            MSG_PAGE_BYTES as u64,
            LibosMemoryRegionKind::Contiguous,
            LibosMemoryRegionLoc::Sysmem,
        ),
    ];
    for (idx, e) in entries.iter().enumerate() {
        let base = idx * 32;
        idx::put_u64(out_page, base, e.id8);
        idx::put_u64(out_page, base + 0x08, e.pa);
        idx::put_u64(out_page, base + 0x10, e.size);
        out_page[base + 0x18] = e.kind;
        out_page[base + 0x19] = e.loc;
    }
    Ok(())
}

/// Host PCI & system metadata for 580 `GSP_SET_SYSTEM_INFO` (`0x3a8` bytes).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GspSystemInfoParams {
    pub gpu_phys_addr: u64,
    pub gpu_phys_fb_addr: u64,
    pub gpu_phys_inst_addr: u64,
    pub domain: u32,
    pub bus: u8,
    pub device: u8,
    pub function: u8,
    pub vendor_id: u16,
    pub device_id: u16,
    pub subvendor_id: u16,
    pub subdevice_id: u16,
    pub revision_id: u8,
    pub is_primary: bool,
    pub max_user_va: u64,
    pub host_page_size: u64,
    pub notify_op_shared_surface_phys_addr: u64,
}

impl GspSystemInfoParams {
    pub const fn domain_bus_dev_fn(&self) -> u64 {
        ((self.domain as u64) << 32)
            | ((self.bus as u64) << 8)
            | (((self.device & 0x1f) as u64) << 3)
            | ((self.function & 0x7) as u64)
    }

    pub fn encode(&self, out: &mut [u8]) -> Result<usize, NvStatus> {
        if out.len() < GSP_SET_SYSTEM_INFO_BYTES {
            return Err(NvStatus::INVALID_ARGUMENT);
        }
        idx::zero(&mut out[..GSP_SET_SYSTEM_INFO_BYTES]);
        // Delegate to the authoritative 580 `GspSystemInfo` encoder (`ga10x_gsp::write_system_info`,
        // matching open-gpu-kernel-modules 580 `gsp_static_config.h:172-226`) and overlay
        // `notifyOpSharedSurfacePhysAddr` (`+0x30`) and `bIsPrimary` (`+0x380`, NOT `+0x68` which
        // is `oorArch`).
        let sys = crate::gpu::ga10x_gsp::SystemInfo {
            bar0: self.gpu_phys_addr,
            bar1: self.gpu_phys_fb_addr,
            bar3: self.gpu_phys_inst_addr,
            io: 0,
            bdf: self.domain_bus_dev_fn(),
            max_user_va: self.max_user_va,
            pci_config_mirror_base: 0x0008_8000,
            pci_config_mirror_size: 0x0000_1000,
            vendor: self.vendor_id,
            device: self.device_id,
            subsystem_vendor: self.subvendor_id,
            subsystem_device: self.subdevice_id,
            revision: self.revision_id,
            host_page_size: self.host_page_size,
            ..crate::gpu::ga10x_gsp::SystemInfo::default()
        };
        crate::gpu::ga10x_gsp::write_system_info(&mut out[..GSP_SET_SYSTEM_INFO_BYTES], &sys)
            .map_err(|_| NvStatus::INVALID_ARGUMENT)?;
        idx::put_u64(out, 0x30, self.notify_op_shared_surface_phys_addr);
        out[0x380] = u8::from(self.is_primary);
        Ok(GSP_SET_SYSTEM_INFO_BYTES)
    }
}

/// Executes a GSP CPU Sequencer `CORE_*` opcode (`5..=8`) on GA102/GA106.
///
/// Preserves [`HsFalconExecError`] fail-closed quiescence classification from
/// [`crate::gpu::gsp_hs_falcon::execute_core_resume_ga102_with`] and across all
/// `CORE_*` primitives so callers know whether GSP/SEC2 are confirmed quiesced
/// and temporary FBIF modifications were restored before releasing DMA backing.
#[inline(never)]
pub fn execute_gsp_sequencer_core_op(
    io: &mut impl RegisterIo,
    op: u32,
    libos_args_dma: u64,
    boot_app_version: u32,
    mut delay_us: impl FnMut(u32),
) -> Result<(), HsFalconExecError> {
    let gsp = FalconRegs::GA102_GSP;
    match op {
        opcode::CORE_RESET => {
            reset_falcon_ga102(io, gsp, 200_000, &mut delay_us).map_err(|err| {
                HsFalconExecError::Unquiesced {
                    exec_err: err,
                    cleanup_err: err,
                    engine_quiesced: false,
                    transcfg_restored: true,
                }
            })?;
            let fbif_ctl_reg = gsp.fbif_base + flcn_off::FBIF_CTL;
            let fbif_ctl = io
                .read32(fbif_ctl_reg)
                .map_err(HsFalconExecError::Quiesced)?;
            if let Err(err) = io.write32(fbif_ctl_reg, fbif_ctl | (1 << 7)) {
                return Err(match io.write32(fbif_ctl_reg, fbif_ctl) {
                    Ok(()) => HsFalconExecError::Quiesced(err),
                    Err(cleanup_err) => HsFalconExecError::Unquiesced {
                        exec_err: err,
                        cleanup_err,
                        engine_quiesced: true,
                        transcfg_restored: false,
                    },
                });
            }
            if let Err(err) = io.write32(gsp.reg_base + flcn_off::DMACTL, 0) {
                return Err(match io.write32(fbif_ctl_reg, fbif_ctl) {
                    Ok(()) => HsFalconExecError::Quiesced(err),
                    Err(cleanup_err) => HsFalconExecError::Unquiesced {
                        exec_err: err,
                        cleanup_err,
                        engine_quiesced: true,
                        transcfg_restored: false,
                    },
                });
            }
            Ok(())
        }
        opcode::CORE_START => {
            start_falcon_cpu_tu102(io, gsp).map_err(|err| HsFalconExecError::Unquiesced {
                exec_err: err,
                cleanup_err: err,
                engine_quiesced: false,
                transcfg_restored: true,
            })
        }
        opcode::CORE_WAIT_FOR_HALT => {
            wait_falcon_halt(io, gsp, 200_000, &mut delay_us).map_err(|err| {
                HsFalconExecError::Unquiesced {
                    exec_err: err,
                    cleanup_err: err,
                    engine_quiesced: false,
                    transcfg_restored: true,
                }
            })
        }
        opcode::CORE_RESUME => crate::gpu::gsp_hs_falcon::execute_core_resume_ga102_with(
            io,
            boot_app_version,
            delay_us,
            |io| program_libos_boot_args_addr(io, libos_args_dma),
        ),
        _ => Err(HsFalconExecError::InvalidInput(NvStatus::INVALID_ARGUMENT)),
    }
}

/// Payload offset inside a single-packet 580.178.04 scratch buffer.
pub const MSG_580_PAYLOAD_OFFSET: usize = MSG_ELEM_HEADER_BYTES + 32;
/// Payload offset inside a 620.73.04 MCTP+NVDM scratch buffer (`24B` header).
pub const MSG_620_NVDM_PAYLOAD_OFFSET: usize = MSG_ELEM_HDR_620_NO_ENC;
/// Payload offset inside a 620.73.04 `NVDM_TYPE_RM_RPC` scratch buffer (`24B + 32B`).
pub const MSG_620_RPC_PAYLOAD_OFFSET: usize = MSG_ELEM_HDR_620_NO_ENC + RPC_HEADER_BYTES;
/// Payload offset inside a 620.73.04 `NVDM_TYPE_GMCAPI` scratch buffer (`24B + 40B`).
pub const MSG_620_GMCAPI_PAYLOAD_OFFSET: usize = MSG_ELEM_HDR_620_NO_ENC + GMCAPI_HEADER_BYTES;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu::nvkv::{cmd as gmc_cmd, sc_key, NvkvWriter, R620GspStaticConfig};
    extern crate std;
    use std::vec;

    struct DummyIo {
        cmd_head: u32,
        cmd_tail: u32,
        msg_head: u32,
        msg_tail: u32,
    }

    impl RegisterIo for DummyIo {
        fn read32(&mut self, offset: u32) -> Result<u32, NvStatus> {
            match offset {
                NV_PGSP_QUEUE_HEAD_0 => Ok(self.cmd_head),
                NV_PGSP_CMDQ_TAIL_0 => Ok(self.cmd_tail),
                NV_PGSP_MSGQ_HEAD_0 => Ok(self.msg_head),
                NV_PGSP_MSGQ_TAIL_0 => Ok(self.msg_tail),
                _ => Ok(0),
            }
        }
        fn write32(&mut self, offset: u32, value: u32) -> Result<(), NvStatus> {
            match offset {
                NV_PGSP_QUEUE_HEAD_0 => self.cmd_head = value,
                NV_PGSP_CMDQ_TAIL_0 => self.cmd_tail = value,
                NV_PGSP_MSGQ_HEAD_0 => self.msg_head = value,
                NV_PGSP_MSGQ_TAIL_0 => self.msg_tail = value,
                _ => {}
            }
            Ok(())
        }
    }

    #[test]
    fn r620_msgq_v2_ring_wrap_and_gmcapi_frame_work() {
        let mut shared = vec![0u8; GSP_SHARED_QUEUE_BYTES_620];
        let mut scratch = vec![0u8; GSP_QUEUE_ELEM_SIZE_MAX_620];
        let mut nvdm_buf = vec![0u8; GSP_QUEUE_ELEM_SIZE_MAX_620];
        let mut io = DummyIo {
            cmd_head: 99,
            cmd_tail: 0,
            msg_head: 0,
            msg_tail: 99,
        };
        let mut q = SysmemGspQueue::new();
        q.init_cmdq_620(&mut shared, &mut io).unwrap();

        // Verify msgqTxHeader v2.0 at cmdq + 0
        assert_eq!(idx::u16(&shared, GSP_CMDQ_OFFSET), 2);
        assert_eq!(idx::u16(&shared, GSP_CMDQ_OFFSET + 2), 0);
        assert_eq!(idx::u32(&shared, GSP_CMDQ_OFFSET + 4), 0x4_0000);
        assert_eq!(idx::u32(&shared, GSP_CMDQ_OFFSET + 8), 0x1000);
        assert_eq!(idx::u32(&shared, GSP_CMDQ_OFFSET + 12), 63);
        assert_eq!(idx::u32(&shared, GSP_CMDQ_OFFSET + 16), 0x1000);
        assert_eq!(io.cmd_head, 0);

        // Before GSP writes statq header, try_link_statq_620 returns Ok(false).
        assert!(!q.try_link_statq_620(&shared, &mut io).unwrap());

        // Simulate GSP writing v2.0 statq header (512 KiB = 127 entries).
        idx::put_u16(&mut shared, GSP_STATQ_OFFSET, 2);
        idx::put_u16(&mut shared, GSP_STATQ_OFFSET + 2, 0);
        idx::put_u32(
            &mut shared,
            GSP_STATQ_OFFSET + 4,
            GSP_STATQ_BYTES_620 as u32,
        );
        idx::put_u32(&mut shared, GSP_STATQ_OFFSET + 8, MSG_PAGE_BYTES as u32);
        idx::put_u32(&mut shared, GSP_STATQ_OFFSET + 12, MSGQ_STATQ_MSG_COUNT_620);
        idx::put_u32(&mut shared, GSP_STATQ_OFFSET + 16, MSGQ_ENTRY_OFF as u32);
        assert!(q.try_link_statq_620(&shared, &mut io).unwrap());
        assert_eq!(io.msg_tail, 0);
        assert_eq!(q.statq_count, 127);

        // Send a multi-page GMCAPI_CMD_GSP_INIT (5000B > 4096B -> 2 elements) across ring wrap!
        q.tx_write_ptr = 62;
        io.cmd_head = 62;
        io.cmd_tail = 62;
        let big_payload = vec![0xabu8; 5000];
        let seq = q
            .send_gmcapi_620(
                &mut shared,
                &mut scratch,
                &mut nvdm_buf,
                &mut io,
                gmc_cmd::GSP_INIT,
                &big_payload,
                49152,
                || {},
            )
            .unwrap();
        assert_eq!(seq, 0);
        assert_eq!(io.cmd_head, 64); // 62 + 2 monotonic!
                                     // Slot 62 holds page 0 (MCTP magic + GMCAPI_HEADER + first bytes), slot 0 holds wrapped page 1!
        let slot62 = GSP_CMDQ_OFFSET + MSGQ_ENTRY_OFF + 62 * MSG_PAGE_BYTES;
        let slot0 = GSP_CMDQ_OFFSET + MSGQ_ENTRY_OFF;
        assert_eq!(idx::u32(&shared, slot62), MCTP_MAGIC);
        assert_eq!(idx::u32(&shared, slot62 + 4), 24 + 40 + 5000);
        assert_eq!(shared[slot0], 0xab);

        // Simulate GSP sending a multi-page GMCAPI response (> 1 page) wrapping across statq
        // slot 126 -> slot 0, preceded by a stale MCTP_MAGIC_SEEN slot at 125!
        q.rx_read_ptr = 125;
        io.msg_tail = 125;
        let slot125 = GSP_STATQ_OFFSET + MSGQ_ENTRY_OFF + 125 * MSG_PAGE_BYTES;
        idx::put_u32(&mut shared, slot125, MCTP_MAGIC_SEEN);
        idx::put_u32(&mut shared, slot125 + 4, 64);

        let mut nvkv_out = vec![0u8; 4600];
        let mut nw = NvkvWriter::new(&mut nvkv_out);
        nw.set_string8(0, sc_key::GPU_NAME_STRING, b"RTX 3060")
            .unwrap();
        let pad_blob = vec![0x5au8; 4100];
        nw.set_array8(0, sc_key::ECID_INFO, &pad_blob).unwrap();
        let nvkv_len = nw.bytes_written();
        let gmc_rep = GmcApiHeader::response(gmc_cmd::GSP_INIT, nvkv_len as u32, seq, 0);
        let nvdm_len = GMCAPI_HEADER_BYTES + nvkv_len;
        let total_mctp = MSG_ELEM_HDR_620_NO_ENC + nvdm_len;
        assert!(total_mctp > MSG_PAGE_BYTES);

        let mut frame = vec![0u8; 2 * MSG_PAGE_BYTES];
        idx::put_u32(&mut frame, 0, MCTP_MAGIC);
        idx::put_u32(&mut frame, 4, total_mctp as u32);
        idx::put_u32(&mut frame, 8, mctp_create_transport_header(1, 1, 0, 0, 0));
        idx::put_u32(&mut frame, 12, mctp_create_nvdm_header(NVDM_TYPE_GMCAPI));
        idx::put_u32(&mut frame, 16, nvdm_len as u32);
        gmc_rep
            .encode(
                &mut frame[MSG_ELEM_HDR_620_NO_ENC..MSG_ELEM_HDR_620_NO_ENC + GMCAPI_HEADER_BYTES],
            )
            .unwrap();
        frame[MSG_ELEM_HDR_620_NO_ENC + GMCAPI_HEADER_BYTES
            ..MSG_ELEM_HDR_620_NO_ENC + GMCAPI_HEADER_BYTES + nvkv_len]
            .copy_from_slice(&nvkv_out[..nvkv_len]);

        let slot126 = GSP_STATQ_OFFSET + MSGQ_ENTRY_OFF + 126 * MSG_PAGE_BYTES;
        let statq_slot0 = GSP_STATQ_OFFSET + MSGQ_ENTRY_OFF;
        shared[slot126..slot126 + MSG_PAGE_BYTES].copy_from_slice(&frame[..MSG_PAGE_BYTES]);
        shared[statq_slot0..statq_slot0 + MSG_PAGE_BYTES]
            .copy_from_slice(&frame[MSG_PAGE_BYTES..2 * MSG_PAGE_BYTES]);
        io.msg_head = 128;

        let mut synced_seen_off = None;
        let (nvdm_t, rlen) = q
            .recv_one_620(
                &mut shared,
                &mut scratch,
                &mut io,
                || {},
                |off| synced_seen_off = Some(off),
            )
            .unwrap()
            .unwrap();
        assert_eq!(nvdm_t, NVDM_TYPE_GMCAPI);
        assert_eq!(rlen, nvdm_len);
        assert_eq!(synced_seen_off, Some(slot126));
        // Verify MCTP_MAGIC_SEEN was stamped back into slot 126 and tail advanced to 128 (slot 0 wrapped)
        assert_eq!(idx::u32(&shared, slot126), MCTP_MAGIC_SEEN);
        assert_eq!(io.msg_tail, 128);

        let dec_hdr = GmcApiHeader::decode(
            &scratch
                [MSG_620_NVDM_PAYLOAD_OFFSET..MSG_620_NVDM_PAYLOAD_OFFSET + GMCAPI_HEADER_BYTES],
        )
        .unwrap();
        assert!(dec_hdr.is_response());
        assert_eq!(dec_hdr.command_id(), gmc_cmd::GSP_INIT);
        let mut cfg = R620GspStaticConfig::empty();
        R620GspStaticConfig::decode_into(
            &scratch[MSG_620_GMCAPI_PAYLOAD_OFFSET..MSG_620_NVDM_PAYLOAD_OFFSET + rlen],
            &mut cfg,
        )
        .unwrap();
        assert_eq!(&cfg.gpu_name[..9], b"RTX 3060\0");
        assert_eq!(
            &scratch[MSG_620_NVDM_PAYLOAD_OFFSET + rlen - 8..MSG_620_NVDM_PAYLOAD_OFFSET + rlen],
            &frame[total_mctp - 8..total_mctp]
        );
    }

    #[test]
    fn r620_msgq_v2_rejects_undersized_statq_and_u32_wrap_collision() {
        let mut shared = vec![0u8; GSP_SHARED_QUEUE_BYTES_620];
        let mut scratch = vec![0u8; GSP_QUEUE_ELEM_SIZE_MAX_620];
        let mut io = DummyIo {
            cmd_head: 0,
            cmd_tail: 0,
            msg_head: 0,
            msg_tail: 0,
        };
        let mut q = SysmemGspQueue::new();
        q.init_cmdq_620(&mut shared, &mut io).unwrap();

        // Undersized statq header (size=2048 < MSG_PAGE_BYTES=4096) must return Err(0x25), not panic.
        idx::put_u16(&mut shared, GSP_STATQ_OFFSET, 2);
        idx::put_u32(&mut shared, GSP_STATQ_OFFSET + 4, 2048);
        idx::put_u32(&mut shared, GSP_STATQ_OFFSET + 8, MSG_PAGE_BYTES as u32);
        idx::put_u32(&mut shared, GSP_STATQ_OFFSET + 12, 1);
        idx::put_u32(&mut shared, GSP_STATQ_OFFSET + 16, 32);
        assert_eq!(q.try_link_statq_620(&shared, &mut io), Err(NvStatus(0x25)));

        // u32 wrap collision guard: head=0, tail=0xffff_fffc with 63 slots -> slot 0 is unread.
        q.tx_write_ptr = 0;
        q.tx_read_ptr = 0xffff_fffc;
        io.cmd_tail = 0xffff_fffc;
        assert_eq!(q.cmdq_free_slots_620(&mut io).unwrap(), 0);
        assert_eq!(
            q.send_nvdm_620(
                &mut shared,
                &mut scratch,
                &mut io,
                NVDM_TYPE_RM_RPC,
                &[1; 32],
                || {},
            ),
            Err(NvStatus(0x1a))
        );
    }

    #[test]
    fn r620_gsp_arguments_cached_and_libos3_layout_match_620_headers() {
        let mut rmargs = [0u8; MSG_PAGE_BYTES];
        write_gsp_rm_init_args_620(
            &mut rmargs,
            0x1_2345_0000,
            193,
            0x1000,
            0x41000,
            0x2_0000_0000,
            0x1000,
            0x3_0000_0000,
            56_128_512,
        )
        .unwrap();
        assert_eq!(idx::u32(&rmargs, 0x00), GSP_ARGUMENTS_MAGIC_VALUE);
        assert_eq!(idx::u16(&rmargs, 0x04), 200);
        assert_eq!(
            u64::from_le_bytes(rmargs[0x08..0x10].try_into().unwrap()),
            GSP_ARGUMENTS_FLAG_STACK_IN_DMEM
        );
        assert_eq!(
            u64::from_le_bytes(rmargs[0x18..0x20].try_into().unwrap()),
            0x1_2345_0000
        );
        assert_eq!(idx::u32(&rmargs, 0x30), 24);
        assert_eq!(idx::u32(&rmargs, 0x38), 0x1_0000);
        assert_eq!(idx::u32(&rmargs, 0x44), 193);
        assert_eq!(
            u64::from_le_bytes(rmargs[0x88..0x90].try_into().unwrap()),
            0x2_0000_0000
        );
        assert_eq!(
            u64::from_le_bytes(rmargs[0x98..0xa0].try_into().unwrap()),
            0x3_0000_0000
        );
        assert_eq!(
            u64::from_le_bytes(rmargs[0xa0..0xa8].try_into().unwrap()),
            56_128_512
        );

        let mut libos = [0u8; MSG_PAGE_BYTES];
        write_libos_init_args_v3_620(
            &mut libos, 0x1_0000, 0x2_0000, 0x3_0000, 0x4_0000, 0x5_0000, 0x6_0000, 0x7_0000,
            0x8_0000, 0x9_0000, 0xa_0000,
        )
        .unwrap();
        // Entry 0 must be LOGINIT
        assert_eq!(
            u64::from_le_bytes(libos[0x08..0x10].try_into().unwrap()),
            0x1_0000
        );
        // Entry 6 is LOGRMON (size 0x1000)
        assert_eq!(
            u64::from_le_bytes(libos[6 * 32 + 0x10..6 * 32 + 0x18].try_into().unwrap()),
            0x1000
        );
        // Entry 9 is OOMRPT (pa 0xa_0000, size 0x4000)
        assert_eq!(
            u64::from_le_bytes(libos[9 * 32 + 0x08..9 * 32 + 0x10].try_into().unwrap()),
            0xa_0000
        );
        assert_eq!(
            u64::from_le_bytes(libos[9 * 32 + 0x10..9 * 32 + 0x18].try_into().unwrap()),
            0x4000
        );
        // Entry 10 is zero terminator
        assert_eq!(
            u64::from_le_bytes(libos[10 * 32..10 * 32 + 8].try_into().unwrap()),
            0
        );
    }

    #[test]
    fn classify_gsp_escape_routes_cpu_rm_subdevice_controls_locally() {
        let make_ctrl_top = |cmd: u32, size: u32| -> [u8; 0x20] {
            let mut top = [0u8; 0x20];
            idx::put_u32(&mut top, 0x00, 0xc1d0_0001);
            idx::put_u32(&mut top, 0x04, 0x0002_0001);
            idx::put_u32(&mut top, 0x08, cmd);
            idx::put_u32(&mut top, 0x10, 0x7ffe_1000);
            idx::put_u32(&mut top, 0x18, size);
            top
        };

        assert_eq!(
            classify_gsp_escape(0x2a, &make_ctrl_top(0x2080_0110, 68)),
            GspEscapeRoute::LocalOnly
        );
        assert_eq!(
            classify_gsp_escape(0x2a, &make_ctrl_top(0x2080_0111, 64)),
            GspEscapeRoute::LocalOnly
        );
        assert_eq!(
            classify_gsp_escape(0x2a, &make_ctrl_top(0x2080_1701, 16)),
            GspEscapeRoute::LocalOnly
        );
        assert_eq!(
            classify_gsp_escape(0x2a, &make_ctrl_top(0x2080_1303, 1028)),
            GspEscapeRoute::LocalOnly
        );
        // Physical GSP-RM controls keep forwarding over the sysmem command queue.
        assert_eq!(
            classify_gsp_escape(0x2a, &make_ctrl_top(0x2080_0102, 564)),
            GspEscapeRoute::ForwardGsp
        );
        assert_eq!(
            classify_gsp_escape(0x2a, &make_ctrl_top(0x2080_1803, 200)),
            GspEscapeRoute::ForwardGsp
        );
        // CPU-RM-only SemaphoreSurface (0x00da) and UserSharedData (0x00de) route locally.
        assert_eq!(
            classify_gsp_escape(0x2a, &make_ctrl_top(0x00da_0001, 8)),
            GspEscapeRoute::LocalOnly
        );
        assert_eq!(
            classify_gsp_escape(0x2a, &make_ctrl_top(0x00de_0001, 8)),
            GspEscapeRoute::LocalOnly
        );
        let mut alloc_da = [0u8; 0x30];
        idx::put_u32(&mut alloc_da, 0x0c, 0x00da);
        assert_eq!(
            classify_gsp_escape(0x2b, &alloc_da),
            GspEscapeRoute::LocalOnly
        );
        let mut alloc_fe = [0u8; 0x30];
        idx::put_u32(&mut alloc_fe, 0x0c, 0x00fe);
        assert_eq!(
            classify_gsp_escape(0x2b, &alloc_fe),
            GspEscapeRoute::LocalOnly
        );
        let mut alloc_70 = [0u8; 0x30];
        idx::put_u32(&mut alloc_70, 0x0c, 0x0070);
        assert_eq!(
            classify_gsp_escape(0x2b, &alloc_70),
            GspEscapeRoute::LocalOnly
        );
        assert_eq!(
            classify_gsp_escape(0x2a, &make_ctrl_top(0x00fe_0101, 229392)),
            GspEscapeRoute::LocalOnly
        );
    }

    #[test]
    fn r620_cmdq_tail_reset_applies_mirrored_full_queue_rule() {
        let mut io = DummyIo {
            cmd_head: 100,
            cmd_tail: 0,
            msg_head: 0,
            msg_tail: 0,
        };
        let mut q = SysmemGspQueue::new();
        q.cmdq_count = 63;
        q.tx_write_ptr = 100;
        // Cached queue is full (100 - 37 == 63), tail reads 0 -> mirrored rule reports full queue free.
        q.tx_read_ptr = 37;
        assert_eq!(q.cmdq_free_slots_620(&mut io).unwrap(), 63);
        assert_eq!(q.tx_read_ptr, 100);

        // Cached queue is partially full (100 - 50 == 50 != 63), tail reads 0 -> keep cached read ptr.
        q.tx_read_ptr = 50;
        assert_eq!(q.cmdq_free_slots_620(&mut io).unwrap(), 13);
        assert_eq!(q.tx_read_ptr, 50);

        // Non-zero out-of-range tail even when full -> keep cached read ptr.
        q.tx_read_ptr = 37;
        io.cmd_tail = 5;
        assert_eq!(q.cmdq_free_slots_620(&mut io).unwrap(), 0);
        assert_eq!(q.tx_read_ptr, 37);

        // Cached queue was already emptied (100 - 100 == 0), tail resets to 0 -> must not stall.
        io.cmd_tail = 0;
        q.tx_read_ptr = 100;
        assert_eq!(q.cmdq_free_slots_620(&mut io).unwrap(), 63);
        assert_eq!(q.tx_read_ptr, 100);
    }

    #[test]
    fn r620_u32_wrap_prevents_self_collision_and_advances_past_boundary() {
        let mut shared = vec![0u8; GSP_SHARED_QUEUE_BYTES_620];
        let mut scratch = vec![0u8; GSP_QUEUE_ELEM_SIZE_MAX_620];
        let mut io = DummyIo {
            cmd_head: 0xffff_ffff,
            cmd_tail: 0xffff_ffff,
            msg_head: 0,
            msg_tail: 0,
        };
        let mut q = SysmemGspQueue::new();
        q.init_cmdq_620(&mut shared, &mut io).unwrap();
        q.tx_write_ptr = 0xffff_ffff;
        q.tx_read_ptr = 0xffff_ffff;
        io.cmd_head = 0xffff_ffff;
        io.cmd_tail = 0xffff_ffff;

        // 0xffff_ffff % 63 == 3, 0 % 63 == 0, 1 % 63 == 1, 2 % 63 == 2, 3 % 63 == 3 (collides).
        // So at most 4 distinct pages can be admitted before wrap collision.
        assert_eq!(q.cmdq_free_slots_620(&mut io).unwrap(), 4);

        // Sending a 5-page payload at 0xffff_ffff must NOT overwrite slot 3 with payload data;
        // instead it emits a 1-page SEEN pad across the wrap boundary to advance tx_write_ptr to 0.
        let payload = vec![0x5au8; 4 * MSG_PAGE_BYTES + 128];
        assert_eq!(
            q.send_nvdm_620(
                &mut shared,
                &mut scratch,
                &mut io,
                NVDM_TYPE_RM_RPC,
                &payload,
                || {},
            ),
            Err(NvStatus(0x1a))
        );
        assert_eq!(q.tx_write_ptr, 0);
        assert_eq!(io.cmd_head, 0);
        let pad_off = q.cmdq_off + MSGQ_ENTRY_OFF + 3 * MSG_PAGE_BYTES;
        assert_eq!(idx::u32(&shared, pad_off), MCTP_MAGIC_SEEN);

        // Once GSP consumes the pad page (tail=0), the 5-page frame succeeds cleanly at slots 0..5.
        io.cmd_tail = 0;
        assert!(q
            .send_nvdm_620(
                &mut shared,
                &mut scratch,
                &mut io,
                NVDM_TYPE_RM_RPC,
                &payload,
                || {},
            )
            .is_ok());
        assert_eq!(q.tx_write_ptr, 5);
    }

    #[test]
    fn fragmented_send_reserves_and_reports_partial_publication_and_rx_errors_stop_queue() {
        let mut shared = vec![0u8; GSP_SHARED_QUEUE_BYTES_620];
        let mut scratch = vec![0u8; GSP_QUEUE_ELEM_SIZE_MAX_620];
        let mut nvdm_buf = vec![0u8; GSP_QUEUE_ELEM_SIZE_MAX_620];
        let mut io = DummyIo {
            cmd_head: 0,
            cmd_tail: 0,
            msg_head: 0,
            msg_tail: 0,
        };
        let mut q = SysmemGspQueue::new();
        q.init_cmdq_620(&mut shared, &mut io).unwrap();

        // Pre-check rejects multi-fragment send before publishing chunk 0 when queue lacks room.
        q.tx_write_ptr = 61;
        q.tx_read_ptr = 0;
        io.cmd_tail = 0;
        let payload = vec![0x33u8; 6000];
        let err = q
            .send_rpc_fragmented_620_tracked(
                &mut shared,
                &mut scratch,
                &mut nvdm_buf,
                &mut io,
                0x4c,
                &payload,
                0,
                3000,
                || {},
            )
            .unwrap_err();
        assert_eq!(err, (NvStatus(0x1a), false));
        assert_eq!(q.tx_write_ptr, 61);
        assert!(!q.tx_broken);

        // R580 doorbell failure after shared head publication must report published=true.
        q.init_cmdq(&mut shared).unwrap();
        let err580 = q
            .send_fragmented_580_tracked(
                &mut shared,
                &mut scratch,
                0x4c,
                &[1u8; 64],
                0,
                256,
                || Err(NvStatus(0x0f)),
                || {},
            )
            .unwrap_err();
        assert_eq!(err580, (NvStatus(0x0f), true));

        // Terminal R620 status-queue framing error marks rx_broken without advancing rx_read_ptr
        // and blocks subsequent sends/receives until reinitialized.
        q.init_cmdq_620(&mut shared, &mut io).unwrap();
        idx::put_u16(&mut shared, GSP_STATQ_OFFSET, 2);
        idx::put_u32(
            &mut shared,
            GSP_STATQ_OFFSET + 4,
            GSP_STATQ_BYTES_620 as u32,
        );
        idx::put_u32(&mut shared, GSP_STATQ_OFFSET + 8, MSG_PAGE_BYTES as u32);
        idx::put_u32(&mut shared, GSP_STATQ_OFFSET + 12, MSGQ_STATQ_MSG_COUNT_620);
        idx::put_u32(&mut shared, GSP_STATQ_OFFSET + 16, MSGQ_ENTRY_OFF as u32);
        assert!(q.try_link_statq_620(&shared, &mut io).unwrap());
        io.msg_head = 1;
        let bad_off = q.statq_off + q.statq_entry_off;
        idx::put_u32(&mut shared, bad_off, 0xdead_beef);
        idx::put_u32(&mut shared, bad_off + 4, MSG_ELEM_HDR_620_NO_ENC as u32);
        assert_eq!(
            q.recv_one_620(&mut shared, &mut scratch, &mut io, || {}, |_| {}),
            Err(NvStatus(0x2f))
        );
        assert_eq!(q.rx_read_ptr, 0);
        assert!(q.rx_broken);
        assert_eq!(
            q.send_nvdm_620(
                &mut shared,
                &mut scratch,
                &mut io,
                NVDM_TYPE_RM_RPC,
                &[1; 16],
                || {},
            ),
            Err(NvStatus(0x40))
        );
    }

    #[test]
    fn r620_recv_retries_transient_short_head_and_skips_16_seen_without_poisoning() {
        #[derive(Clone, Copy)]
        struct SequenceIo {
            cmd_head: u32,
            cmd_tail: u32,
            msg_heads: [u32; 4],
            msg_head_idx: usize,
            msg_tail: u32,
        }
        impl RegisterIo for SequenceIo {
            fn read32(&mut self, offset: u32) -> Result<u32, NvStatus> {
                match offset {
                    NV_PGSP_QUEUE_HEAD_0 => Ok(self.cmd_head),
                    NV_PGSP_CMDQ_TAIL_0 => Ok(self.cmd_tail),
                    NV_PGSP_MSGQ_HEAD_0 => {
                        let v = self.msg_heads[self.msg_head_idx.min(self.msg_heads.len() - 1)];
                        self.msg_head_idx = (self.msg_head_idx + 1).min(self.msg_heads.len() - 1);
                        Ok(v)
                    }
                    NV_PGSP_MSGQ_TAIL_0 => Ok(self.msg_tail),
                    _ => Ok(0),
                }
            }
            fn write32(&mut self, offset: u32, value: u32) -> Result<(), NvStatus> {
                match offset {
                    NV_PGSP_QUEUE_HEAD_0 => self.cmd_head = value,
                    NV_PGSP_MSGQ_TAIL_0 => self.msg_tail = value,
                    _ => {}
                }
                Ok(())
            }
        }

        let mut shared = vec![0u8; GSP_SHARED_QUEUE_BYTES_620];
        let mut scratch = vec![0u8; GSP_QUEUE_ELEM_SIZE_MAX_620];
        let mut io = SequenceIo {
            cmd_head: 0,
            cmd_tail: 0,
            msg_heads: [1, 1, 2, 2],
            msg_head_idx: 0,
            msg_tail: 0,
        };
        let mut q = SysmemGspQueue::new();
        q.init_cmdq_620(&mut shared, &mut io).unwrap();
        idx::put_u16(&mut shared, GSP_STATQ_OFFSET, 2);
        idx::put_u32(
            &mut shared,
            GSP_STATQ_OFFSET + 4,
            GSP_STATQ_BYTES_620 as u32,
        );
        idx::put_u32(&mut shared, GSP_STATQ_OFFSET + 8, MSG_PAGE_BYTES as u32);
        idx::put_u32(&mut shared, GSP_STATQ_OFFSET + 12, MSGQ_STATQ_MSG_COUNT_620);
        idx::put_u32(&mut shared, GSP_STATQ_OFFSET + 16, MSGQ_ENTRY_OFF as u32);
        assert!(q.try_link_statq_620(&shared, &mut io).unwrap());

        // Write a 2-page valid R620 record (mctp_payload_size = MSG_PAGE_BYTES + 32).
        let rec_off = q.statq_off + q.statq_entry_off;
        let mctp_size = MSG_PAGE_BYTES + 32;
        idx::put_u32(&mut shared, rec_off, MCTP_MAGIC);
        idx::put_u32(&mut shared, rec_off + 4, mctp_size as u32);
        idx::put_u32(&mut shared, rec_off + 8, MCTP_HEADER_VERSION_1);
        idx::put_u32(
            &mut shared,
            rec_off + 12,
            mctp_create_nvdm_header(NVDM_TYPE_RM_RPC),
        );
        idx::put_u32(&mut shared, rec_off + 16, 32);

        // First call sees avail=1 < 2 -> reports not ready (Ok(None)) without poisoning rx_broken;
        // next call sees avail=2 -> consumes the complete 2-page record cleanly.
        let first = q
            .recv_one_620(&mut shared, &mut scratch, &mut io, || {}, |_| {})
            .unwrap();
        assert_eq!(first, None);
        assert!(!q.rx_broken);
        assert_eq!(q.rx_read_ptr, 0);

        let got = q
            .recv_one_620(&mut shared, &mut scratch, &mut io, || {}, |_| {})
            .unwrap();
        assert_eq!(got, Some((NVDM_TYPE_RM_RPC, 32)));
        assert!(!q.rx_broken);
        assert_eq!(q.rx_read_ptr, 2);

        // Exactly 16 MCTP_MAGIC_SEEN records consumed -> queue empty -> Ok(None), NOT rx_broken!
        let mut dummy_io = DummyIo {
            cmd_head: 0,
            cmd_tail: 0,
            msg_head: 18,
            msg_tail: 2,
        };
        for slot in 2..18u32 {
            let off = q.statq_off
                + q.statq_entry_off
                + ((slot % q.statq_count) as usize) * MSG_PAGE_BYTES;
            idx::put_u32(&mut shared, off, MCTP_MAGIC_SEEN);
            idx::put_u32(&mut shared, off + 4, MSG_ELEM_HDR_620_NO_ENC as u32);
            idx::put_u32(&mut shared, off + 8, MCTP_HEADER_VERSION_1);
            idx::put_u32(
                &mut shared,
                off + 12,
                mctp_create_nvdm_header(NVDM_TYPE_RM_RPC),
            );
            idx::put_u32(&mut shared, off + 16, 0);
        }
        assert_eq!(
            q.recv_one_620(&mut shared, &mut scratch, &mut dummy_io, || {}, |_| {}),
            Ok(None)
        );
        assert!(!q.rx_broken);
        assert_eq!(q.rx_read_ptr, 18);

        // 16 SEEN records followed by a valid 17th normal record: budget exhaustion returns
        // retryable Ok(None) without poisoning RX, and the next poll receives the 17th record cleanly.
        dummy_io.msg_head = 18 + 17;
        for slot in 18..(18 + 16u32) {
            let off = q.statq_off
                + q.statq_entry_off
                + ((slot % q.statq_count) as usize) * MSG_PAGE_BYTES;
            idx::put_u32(&mut shared, off, MCTP_MAGIC_SEEN);
            idx::put_u32(&mut shared, off + 4, MSG_ELEM_HDR_620_NO_ENC as u32);
            idx::put_u32(&mut shared, off + 8, MCTP_HEADER_VERSION_1);
            idx::put_u32(
                &mut shared,
                off + 12,
                mctp_create_nvdm_header(NVDM_TYPE_RM_RPC),
            );
            idx::put_u32(&mut shared, off + 16, 0);
        }
        let valid_off = q.statq_off
            + q.statq_entry_off
            + (((18 + 16u32) % q.statq_count) as usize) * MSG_PAGE_BYTES;
        idx::put_u32(&mut shared, valid_off, MCTP_MAGIC);
        idx::put_u32(
            &mut shared,
            valid_off + 4,
            (MSG_ELEM_HDR_620_NO_ENC + 16) as u32,
        );
        idx::put_u32(&mut shared, valid_off + 8, MCTP_HEADER_VERSION_1);
        idx::put_u32(
            &mut shared,
            valid_off + 12,
            mctp_create_nvdm_header(NVDM_TYPE_RM_RPC),
        );
        idx::put_u32(&mut shared, valid_off + 16, 16);
        assert_eq!(
            q.recv_one_620(&mut shared, &mut scratch, &mut dummy_io, || {}, |_| {}),
            Ok(None)
        );
        assert!(!q.rx_broken);
        assert_eq!(q.rx_read_ptr, 18 + 16);
        assert_eq!(
            q.recv_one_620(&mut shared, &mut scratch, &mut dummy_io, || {}, |_| {}),
            Ok(Some((NVDM_TYPE_RM_RPC, 16)))
        );
        assert!(!q.rx_broken);
        assert_eq!(q.rx_read_ptr, 18 + 17);
    }

    #[test]
    fn r580_split_request_marks_tx_broken_when_first_fragment_doorbell_fails() {
        let mut shared = vec![0u8; GSP_SHARED_QUEUE_BYTES];
        let mut scratch = vec![0u8; GSP_QUEUE_ELEM_SIZE_MAX_620];
        let mut q = SysmemGspQueue::new();
        q.init_cmdq(&mut shared).unwrap();

        // 1. Single-fragment doorbell failure: published=true, tx_broken stays false.
        let single_err = q
            .send_fragmented_580_tracked(
                &mut shared,
                &mut scratch,
                0x4c,
                &[0x11u8; 64],
                0,
                256,
                || Err(NvStatus(0x0f)),
                || {},
            )
            .unwrap_err();
        assert_eq!(single_err, (NvStatus(0x0f), true));
        assert!(!q.tx_broken);

        // 2. Multi-fragment pre-publication failure (queue full): published=false, tx_broken=false.
        q.init_cmdq(&mut shared).unwrap();
        q.tx_write_ptr = q.cmdq_count - 2;
        let pre_err = q
            .send_fragmented_580_tracked(
                &mut shared,
                &mut scratch,
                0x4c,
                &[0x22u8; 600],
                0,
                256,
                || Ok(()),
                || {},
            )
            .unwrap_err();
        assert_eq!(pre_err, (NvStatus(0x1a), false));
        assert!(!q.tx_broken);

        // 3. Multi-fragment first-fragment doorbell failure: published=true AND tx_broken=true!
        q.init_cmdq(&mut shared).unwrap();
        let split_err = q
            .send_fragmented_580_tracked(
                &mut shared,
                &mut scratch,
                0x4c,
                &[0x33u8; 600],
                0,
                256,
                || Err(NvStatus(0x0f)),
                || {},
            )
            .unwrap_err();
        assert_eq!(split_err, (NvStatus(0x0f), true));
        assert!(q.tx_broken);
    }

    #[test]
    fn sequencer_core_op_preserves_hs_falcon_exec_error_and_restores_fbif() {
        use crate::gpu::gsp_hs_falcon::{
            NV_PGC6_BSI_SECURE_SCRATCH_14, NV_PGC6_BSI_SECURE_SCRATCH_14_RELOAD_DONE,
        };
        use std::collections::BTreeMap;

        struct SeqCoreIo {
            regs: BTreeMap<u32, u32>,
            fail_read: Option<(u32, NvStatus)>,
            fail_write: Option<(u32, NvStatus)>,
            fail_second_write: Option<(u32, NvStatus)>,
            write_counts: BTreeMap<u32, u32>,
        }

        impl SeqCoreIo {
            fn new() -> Self {
                let mut regs = BTreeMap::new();
                let gsp = FalconRegs::GA102_GSP;
                let sec2 = FalconRegs::GA102_SEC2;
                regs.insert(
                    gsp.reg_base + flcn_off::HWCFG2,
                    flcn_off::HWCFG2_RESET_READY,
                );
                regs.insert(
                    sec2.reg_base + flcn_off::HWCFG2,
                    flcn_off::HWCFG2_RESET_READY,
                );
                regs.insert(gsp.fbif_base + flcn_off::FBIF_CTL, 0x15);
                regs.insert(sec2.reg_base + flcn_off::CPUCTL, flcn_off::CPUCTL_HALTED);
                regs.insert(
                    NV_PGC6_BSI_SECURE_SCRATCH_14,
                    NV_PGC6_BSI_SECURE_SCRATCH_14_RELOAD_DONE,
                );
                regs.insert(
                    gsp.reg_base2 + flcn_off::RISCV_CPUCTL,
                    flcn_off::RISCV_CPUCTL_ACTIVE_STAT,
                );
                Self {
                    regs,
                    fail_read: None,
                    fail_write: None,
                    fail_second_write: None,
                    write_counts: BTreeMap::new(),
                }
            }
        }

        impl RegisterIo for SeqCoreIo {
            fn read32(&mut self, offset: u32) -> Result<u32, NvStatus> {
                if let Some((reg, st)) = self.fail_read {
                    if reg == offset {
                        return Err(st);
                    }
                }
                Ok(self.regs.get(&offset).copied().unwrap_or(0))
            }

            fn write32(&mut self, offset: u32, value: u32) -> Result<(), NvStatus> {
                let count = self.write_counts.entry(offset).or_insert(0);
                *count += 1;
                if let Some((reg, st)) = self.fail_write {
                    if reg == offset {
                        return Err(st);
                    }
                }
                if *count >= 2 {
                    if let Some((reg, st)) = self.fail_second_write {
                        if reg == offset {
                            return Err(st);
                        }
                    }
                }
                self.regs.insert(offset, value);
                Ok(())
            }
        }

        let gsp = FalconRegs::GA102_GSP;
        let sec2 = FalconRegs::GA102_SEC2;

        // 1. Unknown opcode -> pre-MMIO InvalidInput.
        let mut io = SeqCoreIo::new();
        let err =
            execute_gsp_sequencer_core_op(&mut io, 99, 0x1_2345_0000, 0x42, |_| {}).unwrap_err();
        assert_eq!(
            err,
            HsFalconExecError::InvalidInput(NvStatus::INVALID_ARGUMENT)
        );
        assert!(err.is_invalid_input());
        assert!(!err.is_quiesced());

        // 2. CORE_RESET happy path sets FBIF_CTL bit 7 and zeroes DMACTL.
        let mut io = SeqCoreIo::new();
        execute_gsp_sequencer_core_op(&mut io, opcode::CORE_RESET, 0, 0, |_| {}).unwrap();
        assert_eq!(
            io.regs[&(gsp.fbif_base + flcn_off::FBIF_CTL)],
            0x15 | (1 << 7)
        );
        assert_eq!(io.regs[&(gsp.reg_base + flcn_off::DMACTL)], 0);

        // 3. CORE_RESET reset error -> Unquiesced { engine_quiesced: false, transcfg_restored: true }.
        let mut io = SeqCoreIo::new();
        io.fail_read = Some((gsp.reg_base + flcn_off::HWCFG2, NvStatus(0x40)));
        assert_eq!(
            execute_gsp_sequencer_core_op(&mut io, opcode::CORE_RESET, 0, 0, |_| {}),
            Err(HsFalconExecError::Unquiesced {
                exec_err: NvStatus(0x40),
                cleanup_err: NvStatus(0x40),
                engine_quiesced: false,
                transcfg_restored: true,
            })
        );

        // 4. CORE_RESET DMACTL write failure restores saved FBIF_CTL -> Quiesced.
        let mut io = SeqCoreIo::new();
        io.fail_write = Some((gsp.reg_base + flcn_off::DMACTL, NvStatus(0x40)));
        assert_eq!(
            execute_gsp_sequencer_core_op(&mut io, opcode::CORE_RESET, 0, 0, |_| {}),
            Err(HsFalconExecError::Quiesced(NvStatus(0x40)))
        );
        assert_eq!(io.regs[&(gsp.fbif_base + flcn_off::FBIF_CTL)], 0x15);

        // 5. CORE_RESET DMACTL write failure + FBIF_CTL restore failure -> Unquiesced.
        let mut io = SeqCoreIo::new();
        io.fail_write = Some((gsp.reg_base + flcn_off::DMACTL, NvStatus(0x40)));
        io.fail_second_write = Some((gsp.fbif_base + flcn_off::FBIF_CTL, NvStatus(0x55)));
        assert_eq!(
            execute_gsp_sequencer_core_op(&mut io, opcode::CORE_RESET, 0, 0, |_| {}),
            Err(HsFalconExecError::Unquiesced {
                exec_err: NvStatus(0x40),
                cleanup_err: NvStatus(0x55),
                engine_quiesced: true,
                transcfg_restored: false,
            })
        );

        // 6. CORE_START / CORE_WAIT_FOR_HALT errors -> Unquiesced.
        let mut io = SeqCoreIo::new();
        io.fail_read = Some((gsp.reg_base + flcn_off::CPUCTL, NvStatus(0x40)));
        assert_eq!(
            execute_gsp_sequencer_core_op(&mut io, opcode::CORE_START, 0, 0, |_| {}),
            Err(HsFalconExecError::Unquiesced {
                exec_err: NvStatus(0x40),
                cleanup_err: NvStatus(0x40),
                engine_quiesced: false,
                transcfg_restored: true,
            })
        );
        assert_eq!(
            execute_gsp_sequencer_core_op(&mut io, opcode::CORE_WAIT_FOR_HALT, 0, 0, |_| {}),
            Err(HsFalconExecError::Unquiesced {
                exec_err: NvStatus(0x40),
                cleanup_err: NvStatus(0x40),
                engine_quiesced: false,
                transcfg_restored: true,
            })
        );

        // 7. CORE_RESUME happy path programs boot args via program_libos_boot_args_addr.
        let mut io = SeqCoreIo::new();
        let args_dma = 0x0000_0001_abcd_0000u64;
        execute_gsp_sequencer_core_op(&mut io, opcode::CORE_RESUME, args_dma, 0x42, |_| {})
            .unwrap();
        assert_eq!(
            io.regs[&(gsp.reg_base + flcn_off::MAILBOX0)],
            args_dma as u32
        );
        assert_eq!(
            io.regs[&(gsp.reg_base + flcn_off::MAILBOX1)],
            (args_dma >> 32) as u32
        );
        assert_eq!(io.regs[&(gsp.reg_base + flcn_off::FALCON_OS)], 0x42);

        // 8. CORE_RESUME with SEC2 not halted -> Unquiesced(0x55) preserved verbatim.
        let mut io = SeqCoreIo::new();
        io.regs.insert(sec2.reg_base + flcn_off::CPUCTL, 0);
        assert_eq!(
            execute_gsp_sequencer_core_op(&mut io, opcode::CORE_RESUME, args_dma, 0x42, |_| {}),
            Err(HsFalconExecError::Unquiesced {
                exec_err: NvStatus(0x55),
                cleanup_err: NvStatus(0x55),
                engine_quiesced: false,
                transcfg_restored: true,
            })
        );

        // 9. CORE_RESUME reload failure with SEC2 halted & GSP inactive -> Quiesced(0x65).
        let mut io = SeqCoreIo::new();
        io.regs.insert(sec2.reg_base + flcn_off::MAILBOX0, 0xdead);
        io.regs.insert(gsp.reg_base2 + flcn_off::RISCV_CPUCTL, 0);
        assert_eq!(
            execute_gsp_sequencer_core_op(&mut io, opcode::CORE_RESUME, args_dma, 0x42, |_| {}),
            Err(HsFalconExecError::Quiesced(NvStatus(0x65)))
        );
        assert_eq!(io.regs[&(gsp.reg_base + flcn_off::MAILBOX0)], 0);
        assert_eq!(io.regs[&(gsp.reg_base + flcn_off::MAILBOX1)], 0);
    }

    #[test]
    fn r620_nvkv_system_info_and_static_config_validate_for_install_over_msgq() {
        use crate::gpu::nvkv::{host_arch, sc_present, R620SystemInfo};

        let mut shared = vec![0u8; GSP_SHARED_QUEUE_BYTES_620];
        let mut scratch = vec![0u8; GSP_QUEUE_ELEM_SIZE_MAX_620];
        let mut nvdm_buf = vec![0u8; GSP_QUEUE_ELEM_SIZE_MAX_620];
        let mut io = DummyIo {
            cmd_head: 0,
            cmd_tail: 0,
            msg_head: 0,
            msg_tail: 0,
        };
        let mut q = SysmemGspQueue::new();
        q.init_cmdq_620(&mut shared, &mut io).unwrap();

        // Encode R620SystemInfo with all #663 explicit fields and send via GMCAPI_CMD_GSP_INIT.
        let sys_info = R620SystemInfo {
            gpu_phys_addr: 0xfa00_0000,
            gpu_phys_fb_addr: 0x0000_00c0_0000_0000,
            gpu_phys_inst_addr: 0x0000_00c4_0000_0000,
            gpu_phys_io_addr: 0xe000,
            domain: 0,
            bus: 1,
            device: 0,
            function: 0,
            vendor_id: 0x10de,
            device_id: 0x2504,
            subvendor_id: 0x10de,
            subdevice_id: 0x1525,
            revision_id: 0xa1,
            host_arch: host_arch::X86_64,
            pci_config_mirror_base: 0x0008_8000,
            pci_config_mirror_size: 0x0000_1000,
            flr_supported: true,
            bar0_64b_supported: false,
            is_primary: true,
            console_mem_size: 0x0100_0000,
            max_user_va: 0x0000_7fff_ffff_f000,
            host_page_size: 0x1000,
            notify_op_shared_surface_phys_addr: 0,
            enable_resizable_bar: false,
            enable_dyn_bar1_p2p: false,
            unpriv_profiling: false,
            disable_ecc: false,
            hypervisor_type: 4,
            is_grid_build: false,
            sriov_total_vfs: 0,
            sriov_first_vf_offset: 0,
            sriov_vf_flags: 0,
            vf_first_bar0: 0,
            vf_first_bar1: 0,
            vf_first_bar2: 0,
            driver_version: "620.73.04",
            driver_changelist: 39357056,
        };
        let mut si_buf = vec![0u8; 4096];
        let si_len = sys_info.encode_nvkv(&mut si_buf).unwrap();
        let seq = q
            .send_gmcapi_620(
                &mut shared,
                &mut scratch,
                &mut nvdm_buf,
                &mut io,
                gmc_cmd::GSP_INIT,
                &si_buf[..si_len],
                49152,
                || {},
            )
            .unwrap();
        assert_eq!(seq, 0);
        assert_eq!(io.cmd_head, 1);

        // Link statq and stage a sparse response (missing required install keys) followed by a
        // complete response; validate_for_install() must reject the sparse one and accept the full one.
        idx::put_u16(&mut shared, GSP_STATQ_OFFSET, 2);
        idx::put_u32(
            &mut shared,
            GSP_STATQ_OFFSET + 4,
            GSP_STATQ_BYTES_620 as u32,
        );
        idx::put_u32(&mut shared, GSP_STATQ_OFFSET + 8, MSG_PAGE_BYTES as u32);
        idx::put_u32(&mut shared, GSP_STATQ_OFFSET + 12, MSGQ_STATQ_MSG_COUNT_620);
        idx::put_u32(&mut shared, GSP_STATQ_OFFSET + 16, MSGQ_ENTRY_OFF as u32);
        assert!(q.try_link_statq_620(&shared, &mut io).unwrap());

        let write_statq_gmc = |shared: &mut [u8], slot: usize, payload: &[u8]| {
            let off = GSP_STATQ_OFFSET + MSGQ_ENTRY_OFF + slot * MSG_PAGE_BYTES;
            let nvdm_len = GMCAPI_HEADER_BYTES + payload.len();
            let total_mctp = MSG_ELEM_HDR_620_NO_ENC + nvdm_len;
            idx::put_u32(shared, off, MCTP_MAGIC);
            idx::put_u32(shared, off + 4, total_mctp as u32);
            idx::put_u32(shared, off + 8, mctp_create_transport_header(1, 1, 0, 0, 0));
            idx::put_u32(shared, off + 12, mctp_create_nvdm_header(NVDM_TYPE_GMCAPI));
            idx::put_u32(shared, off + 16, nvdm_len as u32);
            GmcApiHeader::response(gmc_cmd::GSP_INIT, payload.len() as u32, seq, 0)
                .encode(
                    &mut shared[off + MSG_ELEM_HDR_620_NO_ENC
                        ..off + MSG_ELEM_HDR_620_NO_ENC + GMCAPI_HEADER_BYTES],
                )
                .unwrap();
            shared[off + MSG_620_GMCAPI_PAYLOAD_OFFSET
                ..off + MSG_620_GMCAPI_PAYLOAD_OFFSET + payload.len()]
                .copy_from_slice(payload);
        };

        // Slot 0: sparse response with only GPU_NAME_STRING.
        let mut sparse_nvkv = vec![0u8; 256];
        let mut nw = NvkvWriter::new(&mut sparse_nvkv);
        nw.set_string8(0, sc_key::GPU_NAME_STRING, b"RTX 3060")
            .unwrap();
        let sparse_len = nw.bytes_written();
        write_statq_gmc(&mut shared, 0, &sparse_nvkv[..sparse_len]);

        // Slot 1: complete static config satisfying REQUIRED_FOR_INSTALL + region 0 bounds.
        let mut full_nvkv = vec![0u8; 512];
        let mut nw = NvkvWriter::new(&mut full_nvkv);
        nw.set_string8(0, sc_key::GPU_NAME_STRING, b"RTX 3060")
            .unwrap();
        nw.set_seq64(0, sc_key::FB_LENGTH, &[0x0000_0003_0000_0000])
            .unwrap();
        nw.set_seq32(
            0,
            sc_key::INTERNAL_CLIENT_HANDLE,
            &[0xc1d0_0001, 0x0008_0001, 0x2080_0001],
        )
        .unwrap();
        nw.set_imm32(0, sc_key::FB_REGION_COUNT, 1).unwrap();
        nw.set_seq64(0, sc_key::FB_REGION_BASE, &[0, 0x0000_0002_ffff_ffff])
            .unwrap();
        let full_len = nw.bytes_written();
        write_statq_gmc(&mut shared, 1, &full_nvkv[..full_len]);
        io.msg_head = 2;

        // First receive: sparse config decodes, records GPU_NAME presence, fails validate_for_install.
        let (nvdm_t, rlen) = q
            .recv_one_620(&mut shared, &mut scratch, &mut io, || {}, |_| {})
            .unwrap()
            .unwrap();
        assert_eq!(nvdm_t, NVDM_TYPE_GMCAPI);
        let mut cfg = R620GspStaticConfig::empty();
        R620GspStaticConfig::decode_into(
            &scratch[MSG_620_GMCAPI_PAYLOAD_OFFSET..MSG_620_NVDM_PAYLOAD_OFFSET + rlen],
            &mut cfg,
        )
        .unwrap();
        assert!(cfg.has_fields(sc_present::GPU_NAME));
        assert!(!cfg.has_fields(sc_present::REQUIRED_FOR_INSTALL));
        assert_eq!(cfg.validate_for_install(), Err(NvStatus(0x25)));

        // Second receive: full config decodes and passes validate_for_install.
        let (nvdm_t, rlen) = q
            .recv_one_620(&mut shared, &mut scratch, &mut io, || {}, |_| {})
            .unwrap()
            .unwrap();
        assert_eq!(nvdm_t, NVDM_TYPE_GMCAPI);
        R620GspStaticConfig::decode_into(
            &scratch[MSG_620_GMCAPI_PAYLOAD_OFFSET..MSG_620_NVDM_PAYLOAD_OFFSET + rlen],
            &mut cfg,
        )
        .unwrap();
        assert!(cfg.has_fields(sc_present::REQUIRED_FOR_INSTALL));
        assert_eq!(cfg.validate_for_install(), Ok(()));
    }

    #[test]
    fn record_stale_request_preserves_awaiting_continuation_across_evictions() {
        let mut q = SysmemGspQueue::new();

        // Record an awaiting stale reply at slot 0 (primary already seen, awaiting cont seq 11),
        // then overflow the 8-slot table with 12 non-awaiting timeouts.
        q.record_stale_request(func::GSP_RM_CONTROL, 10, 11, true);
        for i in 0..12u32 {
            q.record_stale_request(func::GSP_RM_CONTROL, 20 + i, 21 + i, false);
        }
        let cont11 = RpcHeader::request(func::CONTINUATION_RECORD, 16, 11, 0);
        let cont12 = RpcHeader::request(func::CONTINUATION_RECORD, 16, 12, 0);
        assert!(q.consume_stale_reply(&cont11, 50));
        assert!(q.consume_stale_reply(&cont12, 50));

        // Even when ALL 8 slots hold awaiting entries and a 9th forces eviction of the oldest
        // awaiting entry, its next_cont_seq must be preserved in evicted_cont_seq.
        q.reset_stale_replies();
        for i in 0..8u32 {
            q.record_stale_request(func::GSP_RM_CONTROL, 100 + i * 2, 101 + i * 2, true);
        }
        q.record_stale_request(func::GSP_RM_CONTROL, 200, 201, true);
        let evicted_cont = RpcHeader::request(func::CONTINUATION_RECORD, 16, 101, 0);
        let evicted_cont_next = RpcHeader::request(func::CONTINUATION_RECORD, 16, 102, 0);
        assert!(q.consume_stale_reply(&evicted_cont, 300));
        assert!(q.consume_stale_reply(&evicted_cont_next, 300));
    }

    #[test]
    fn r620_try_link_statq_leaves_unlinked_on_tail_write_failure() {
        struct FailTailWriteIo {
            fail_tail_write: bool,
            msg_tail: u32,
        }
        impl RegisterIo for FailTailWriteIo {
            fn read32(&mut self, offset: u32) -> Result<u32, NvStatus> {
                match offset {
                    NV_PGSP_MSGQ_TAIL_0 => Ok(self.msg_tail),
                    _ => Ok(0),
                }
            }
            fn write32(&mut self, offset: u32, value: u32) -> Result<(), NvStatus> {
                if offset == NV_PGSP_MSGQ_TAIL_0 {
                    if self.fail_tail_write {
                        return Err(NvStatus(0x40));
                    }
                    self.msg_tail = value;
                }
                Ok(())
            }
        }

        let mut shared = vec![0u8; GSP_SHARED_QUEUE_BYTES_620];
        let mut scratch = vec![0u8; GSP_QUEUE_ELEM_SIZE_MAX_620];
        let mut io = FailTailWriteIo {
            fail_tail_write: true,
            msg_tail: 77,
        };
        let mut q = SysmemGspQueue::new();
        q.init_cmdq_620(&mut shared, &mut io).unwrap();

        idx::put_u16(&mut shared, GSP_STATQ_OFFSET, 2);
        idx::put_u32(
            &mut shared,
            GSP_STATQ_OFFSET + 4,
            GSP_STATQ_BYTES_620 as u32,
        );
        idx::put_u32(&mut shared, GSP_STATQ_OFFSET + 8, MSG_PAGE_BYTES as u32);
        idx::put_u32(&mut shared, GSP_STATQ_OFFSET + 12, MSGQ_STATQ_MSG_COUNT_620);
        idx::put_u32(&mut shared, GSP_STATQ_OFFSET + 16, MSGQ_ENTRY_OFF as u32);

        // Failed initial tail write must keep statq unlinked and preserve previous fields.
        assert_eq!(q.try_link_statq_620(&shared, &mut io), Err(NvStatus(0x40)));
        assert!(!q.statq_linked);
        assert_eq!(q.statq_count, 0);
        assert_eq!(
            q.recv_one_620(&mut shared, &mut scratch, &mut io, || {}, |_| {}),
            Ok(None)
        );

        // Once the tail write succeeds, statq links cleanly with cursors at 0.
        io.fail_tail_write = false;
        assert_eq!(q.try_link_statq_620(&shared, &mut io), Ok(true));
        assert!(q.statq_linked);
        assert_eq!(q.statq_count, MSGQ_STATQ_MSG_COUNT_620);
        assert_eq!(q.rx_read_ptr, 0);
        assert_eq!(q.rx_write_ptr, 0);
        assert_eq!(io.msg_tail, 0);
    }

    #[test]
    fn r620_send_nvdm_ranged_syncs_actual_slots_across_u32_wrap() {
        let mut shared = vec![0u8; GSP_SHARED_QUEUE_BYTES_620];
        let mut scratch = vec![0u8; GSP_QUEUE_ELEM_SIZE_MAX_620];
        let mut io = DummyIo {
            cmd_head: u32::MAX,
            cmd_tail: u32::MAX,
            msg_head: 0,
            msg_tail: 0,
        };
        let mut q = SysmemGspQueue::new();
        q.init_cmdq_620(&mut shared, &mut io).unwrap();
        let base = q.cmdq_off + MSGQ_ENTRY_OFF;

        // 63-slot ring at head=tail=u32::MAX: 2-page frame writes slot 3 (u32::MAX % 63) and slot 0.
        q.tx_write_ptr = u32::MAX;
        q.tx_read_ptr = u32::MAX;
        io.cmd_head = u32::MAX;
        io.cmd_tail = u32::MAX;
        let payload_2p = vec![0x77u8; MSG_PAGE_BYTES + 64];
        let mut ranges = vec![];
        q.send_nvdm_620_ranged(
            &mut shared,
            &mut scratch,
            &mut io,
            NVDM_TYPE_RM_RPC,
            &payload_2p,
            |off, len| ranges.push((off, len)),
        )
        .unwrap();
        assert_eq!(
            ranges,
            vec![
                (base + 3 * MSG_PAGE_BYTES, MSG_PAGE_BYTES),
                (base, MSG_PAGE_BYTES)
            ]
        );
        assert_eq!(q.tx_write_ptr, 1);

        // 4-page frame at head=tail=u32::MAX writes slots 3, 0, 1, 2 -> two contiguous ranges.
        q.tx_write_ptr = u32::MAX;
        q.tx_read_ptr = u32::MAX;
        io.cmd_head = u32::MAX;
        io.cmd_tail = u32::MAX;
        let payload_4p = vec![0x88u8; 3 * MSG_PAGE_BYTES + 64];
        ranges.clear();
        q.send_nvdm_620_ranged(
            &mut shared,
            &mut scratch,
            &mut io,
            NVDM_TYPE_RM_RPC,
            &payload_4p,
            |off, len| ranges.push((off, len)),
        )
        .unwrap();
        assert_eq!(
            ranges,
            vec![
                (base + 3 * MSG_PAGE_BYTES, MSG_PAGE_BYTES),
                (base, 3 * MSG_PAGE_BYTES),
            ]
        );

        // Ordinary ring wrap (slot 62 -> slot 0) still emits two contiguous ranges.
        q.tx_write_ptr = 62;
        q.tx_read_ptr = 62;
        io.cmd_head = 62;
        io.cmd_tail = 62;
        ranges.clear();
        q.send_nvdm_620_ranged(
            &mut shared,
            &mut scratch,
            &mut io,
            NVDM_TYPE_RM_RPC,
            &payload_2p,
            |off, len| ranges.push((off, len)),
        )
        .unwrap();
        assert_eq!(
            ranges,
            vec![
                (base + 62 * MSG_PAGE_BYTES, MSG_PAGE_BYTES),
                (base, MSG_PAGE_BYTES)
            ]
        );
    }

    #[test]
    fn r620_send_nvdm_flushes_payload_after_wrap_pad_in_same_call() {
        struct CountingPadIo {
            cmd_head: u32,
            cmd_tail: u32,
            head_writes: std::vec::Vec<u32>,
        }
        impl RegisterIo for CountingPadIo {
            fn read32(&mut self, offset: u32) -> Result<u32, NvStatus> {
                match offset {
                    NV_PGSP_QUEUE_HEAD_0 => Ok(self.cmd_head),
                    NV_PGSP_CMDQ_TAIL_0 => Ok(self.cmd_tail),
                    _ => Ok(0),
                }
            }
            fn write32(&mut self, offset: u32, value: u32) -> Result<(), NvStatus> {
                if offset == NV_PGSP_QUEUE_HEAD_0 {
                    self.head_writes.push(value);
                    self.cmd_head = value;
                    // Simulate GSP immediately consuming the wrap-pad at head == 0 so the same
                    // send_nvdm_620 call proceeds directly to writing the 5-page payload.
                    if value == 0 {
                        self.cmd_tail = 0;
                    }
                }
                Ok(())
            }
        }

        let mut shared = vec![0u8; GSP_SHARED_QUEUE_BYTES_620];
        let mut scratch = vec![0u8; GSP_QUEUE_ELEM_SIZE_MAX_620];
        let mut io = CountingPadIo {
            cmd_head: 0,
            cmd_tail: 0,
            head_writes: vec![],
        };
        let mut q = SysmemGspQueue::new();
        q.init_cmdq_620(&mut shared, &mut io).unwrap();
        io.head_writes.clear();
        q.tx_write_ptr = u32::MAX;
        q.tx_read_ptr = u32::MAX;
        io.cmd_head = u32::MAX;
        io.cmd_tail = u32::MAX;

        let payload = vec![0x5au8; 4 * MSG_PAGE_BYTES + 128];
        let mut sync_calls = 0usize;
        q.send_nvdm_620(
            &mut shared,
            &mut scratch,
            &mut io,
            NVDM_TYPE_RM_RPC,
            &payload,
            || {
                sync_calls += 1;
            },
        )
        .unwrap();
        let base = q.cmdq_off + MSGQ_ENTRY_OFF;
        assert_eq!(io.head_writes, vec![0, 5]);
        assert!(sync_calls >= 2);
        assert_eq!(idx::u32(&shared, base), MCTP_MAGIC);
        assert_eq!(q.tx_write_ptr, 5);
    }

    #[test]
    fn r620_recv_rejects_frame_larger_than_statq_ring_before_transient_retry() {
        let mut shared = vec![0u8; GSP_SHARED_QUEUE_BYTES_620];
        let mut scratch = vec![0u8; GSP_QUEUE_ELEM_SIZE_MAX_620];
        let mut io = DummyIo {
            cmd_head: 0,
            cmd_tail: 0,
            msg_head: 1,
            msg_tail: 0,
        };
        let mut q = SysmemGspQueue::new();
        q.init_cmdq_620(&mut shared, &mut io).unwrap();

        // Link a valid 1-slot R620 status ring (header page + 1 message page).
        idx::put_u16(&mut shared, GSP_STATQ_OFFSET, 2);
        idx::put_u32(
            &mut shared,
            GSP_STATQ_OFFSET + 4,
            (2 * MSG_PAGE_BYTES) as u32,
        );
        idx::put_u32(&mut shared, GSP_STATQ_OFFSET + 8, MSG_PAGE_BYTES as u32);
        idx::put_u32(&mut shared, GSP_STATQ_OFFSET + 12, 1);
        idx::put_u32(&mut shared, GSP_STATQ_OFFSET + 16, MSGQ_ENTRY_OFF as u32);
        assert_eq!(q.try_link_statq_620(&shared, &mut io), Ok(true));
        assert_eq!(q.statq_count, 1);

        // Stage a 2-page header in a 1-slot ring: can never fit -> must fail immediately with 0x2f.
        let off = q.statq_off + q.statq_entry_off;
        idx::put_u32(&mut shared, off, MCTP_MAGIC);
        idx::put_u32(&mut shared, off + 4, (MSG_PAGE_BYTES + 32) as u32);
        idx::put_u32(&mut shared, off + 8, MCTP_HEADER_VERSION_1);
        idx::put_u32(
            &mut shared,
            off + 12,
            mctp_create_nvdm_header(NVDM_TYPE_RM_RPC),
        );
        idx::put_u32(&mut shared, off + 16, 32);
        assert_eq!(
            q.recv_one_620(&mut shared, &mut scratch, &mut io, || {}, |_| {}),
            Err(NvStatus(0x2f))
        );
        assert!(q.rx_broken);

        // A 2-page frame in a 2-slot ring with only 1 element visible still returns Ok(None).
        q.init_cmdq_620(&mut shared, &mut io).unwrap();
        idx::put_u16(&mut shared, GSP_STATQ_OFFSET, 2);
        idx::put_u32(
            &mut shared,
            GSP_STATQ_OFFSET + 4,
            (3 * MSG_PAGE_BYTES) as u32,
        );
        idx::put_u32(&mut shared, GSP_STATQ_OFFSET + 8, MSG_PAGE_BYTES as u32);
        idx::put_u32(&mut shared, GSP_STATQ_OFFSET + 12, 2);
        idx::put_u32(&mut shared, GSP_STATQ_OFFSET + 16, MSGQ_ENTRY_OFF as u32);
        assert_eq!(q.try_link_statq_620(&shared, &mut io), Ok(true));
        io.msg_head = 1;
        assert_eq!(
            q.recv_one_620(&mut shared, &mut scratch, &mut io, || {}, |_| {}),
            Ok(None)
        );
        assert!(!q.rx_broken);
    }

    #[test]
    fn r620_recv_tail_write_failure_fails_closed_on_normal_and_seen_paths() {
        struct FailTailAfterLinkIo {
            msg_head: u32,
            msg_tail: u32,
            fail_nonzero_tail: bool,
        }
        impl RegisterIo for FailTailAfterLinkIo {
            fn read32(&mut self, offset: u32) -> Result<u32, NvStatus> {
                match offset {
                    NV_PGSP_MSGQ_HEAD_0 => Ok(self.msg_head),
                    NV_PGSP_MSGQ_TAIL_0 => Ok(self.msg_tail),
                    _ => Ok(0),
                }
            }
            fn write32(&mut self, offset: u32, value: u32) -> Result<(), NvStatus> {
                if offset == NV_PGSP_MSGQ_TAIL_0 {
                    if self.fail_nonzero_tail && value != 0 {
                        return Err(NvStatus(0x40));
                    }
                    self.msg_tail = value;
                }
                Ok(())
            }
        }

        let mut shared = vec![0u8; GSP_SHARED_QUEUE_BYTES_620];
        let mut scratch = vec![0u8; GSP_QUEUE_ELEM_SIZE_MAX_620];
        let mut io = FailTailAfterLinkIo {
            msg_head: 1,
            msg_tail: 0,
            fail_nonzero_tail: true,
        };
        let mut q = SysmemGspQueue::new();
        q.init_cmdq_620(&mut shared, &mut io).unwrap();
        idx::put_u16(&mut shared, GSP_STATQ_OFFSET, 2);
        idx::put_u32(
            &mut shared,
            GSP_STATQ_OFFSET + 4,
            GSP_STATQ_BYTES_620 as u32,
        );
        idx::put_u32(&mut shared, GSP_STATQ_OFFSET + 8, MSG_PAGE_BYTES as u32);
        idx::put_u32(&mut shared, GSP_STATQ_OFFSET + 12, MSGQ_STATQ_MSG_COUNT_620);
        idx::put_u32(&mut shared, GSP_STATQ_OFFSET + 16, MSGQ_ENTRY_OFF as u32);
        assert_eq!(q.try_link_statq_620(&shared, &mut io), Ok(true));

        // 1. Normal record tail-write failure: fails closed with rx_broken=true, cursor unchanged,
        // and subsequent polls never report Ok(None) or skip the record.
        let off = q.statq_off + q.statq_entry_off;
        idx::put_u32(&mut shared, off, MCTP_MAGIC);
        idx::put_u32(&mut shared, off + 4, (MSG_ELEM_HDR_620_NO_ENC + 8) as u32);
        idx::put_u32(&mut shared, off + 8, MCTP_HEADER_VERSION_1);
        idx::put_u32(
            &mut shared,
            off + 12,
            mctp_create_nvdm_header(NVDM_TYPE_RM_RPC),
        );
        idx::put_u32(&mut shared, off + 16, 8);
        assert_eq!(
            q.recv_one_620(&mut shared, &mut scratch, &mut io, || {}, |_| {}),
            Err(NvStatus(0x40))
        );
        assert_eq!(q.rx_read_ptr, 0);
        assert!(q.rx_broken);
        assert_eq!(
            q.recv_one_620(&mut shared, &mut scratch, &mut io, || {}, |_| {}),
            Err(NvStatus(0x2f))
        );
        assert_eq!(
            q.send_nvdm_620(
                &mut shared,
                &mut scratch,
                &mut io,
                NVDM_TYPE_RM_RPC,
                &[0; 8],
                || {}
            ),
            Err(NvStatus(0x40))
        );

        // 2. SEEN-skip branch tail-write failure: same fail-closed behavior with cursor unchanged.
        q.init_cmdq_620(&mut shared, &mut io).unwrap();
        assert_eq!(q.try_link_statq_620(&shared, &mut io), Ok(true));
        idx::put_u32(&mut shared, off, MCTP_MAGIC_SEEN);
        idx::put_u32(&mut shared, off + 4, MSG_ELEM_HDR_620_NO_ENC as u32);
        assert_eq!(
            q.recv_one_620(&mut shared, &mut scratch, &mut io, || {}, |_| {}),
            Err(NvStatus(0x40))
        );
        assert_eq!(q.rx_read_ptr, 0);
        assert!(q.rx_broken);
        assert_eq!(
            q.recv_one_620(&mut shared, &mut scratch, &mut io, || {}, |_| {}),
            Err(NvStatus(0x2f))
        );
    }

    #[test]
    fn r580_recv_rejects_short_shared_mem_slice_without_panicking() {
        let mut shared = vec![0u8; GSP_SHARED_QUEUE_BYTES];
        let mut scratch = vec![0u8; GSP_QUEUE_ELEM_SIZE_MAX_620];
        let mut q = SysmemGspQueue::new();
        q.init_cmdq(&mut shared).unwrap();

        // Populate a valid R580 statq header (`version = 0`, `SWAP_RX = 1`).
        idx::put_u32(&mut shared, GSP_STATQ_OFFSET, 0);
        idx::put_u32(&mut shared, GSP_STATQ_OFFSET + 4, GSP_STATQ_BYTES as u32);
        idx::put_u32(&mut shared, GSP_STATQ_OFFSET + 8, MSG_PAGE_BYTES as u32);
        idx::put_u32(&mut shared, GSP_STATQ_OFFSET + 12, MSGQ_MSG_COUNT);
        idx::put_u32(&mut shared, GSP_STATQ_OFFSET + 16, 0);
        idx::put_u32(&mut shared, GSP_STATQ_OFFSET + 20, MSGQ_FLAGS_SWAP_RX);
        idx::put_u32(&mut shared, GSP_STATQ_OFFSET + 24, MSGQ_RX_HDR_OFF as u32);
        idx::put_u32(&mut shared, GSP_STATQ_OFFSET + 28, MSGQ_ENTRY_OFF as u32);
        assert_eq!(q.try_link_statq(&shared), Ok(true));

        // Short slices ending at or inside the statq header must return INVALID_ARGUMENT, not panic.
        assert_eq!(
            q.recv_one_580(&mut shared[..GSP_STATQ_OFFSET], &mut scratch, || {}, |_| {}),
            Err(NvStatus::INVALID_ARGUMENT)
        );
        assert_eq!(
            q.recv_one_580(
                &mut shared[..GSP_STATQ_OFFSET + 0x13],
                &mut scratch,
                || {},
                |_| {},
            ),
            Err(NvStatus::INVALID_ARGUMENT)
        );
        assert!(!q.rx_broken);

        // Full slice continues to work normally.
        assert_eq!(
            q.recv_one_580(&mut shared, &mut scratch, || {}, |_| {}),
            Ok(None)
        );
    }

    #[test]
    fn gsp_set_system_info_encoders_agree_with_580_layout() {
        let params = GspSystemInfoParams {
            gpu_phys_addr: 0xfa00_0000,
            gpu_phys_fb_addr: 0x0000_00c0_0000_0000,
            gpu_phys_inst_addr: 0x0000_00c4_0000_0000,
            domain: 0,
            bus: 1,
            device: 0,
            function: 0,
            vendor_id: 0x10de,
            device_id: 0x2504,
            subvendor_id: 0x10de,
            subdevice_id: 0x1525,
            revision_id: 0xa1,
            is_primary: true,
            max_user_va: 0x0000_7fff_ffff_f000,
            host_page_size: 0x1000,
            notify_op_shared_surface_phys_addr: 0x1_2345_0000,
        };
        let mut buf = vec![0xeeu8; GSP_SET_SYSTEM_INFO_BYTES];
        assert_eq!(params.encode(&mut buf), Ok(GSP_SET_SYSTEM_INFO_BYTES));

        // Verify exact 580 `GspSystemInfo` (`gsp_static_config.h:172-226`) offsets:
        // +0x48 = maxUserVa, +0x50/+0x54 = pciConfigMirrorBase/Size, +0x68 = oorArch (0 = X86_64),
        // +0x344 = hypervisorType (4 = UNKNOWN), +0x380 = bIsPrimary, +0x398 = hostPageSize.
        assert_eq!(
            u64::from_le_bytes(buf[0x30..0x38].try_into().unwrap()),
            0x1_2345_0000
        );
        assert_eq!(
            u64::from_le_bytes(buf[0x48..0x50].try_into().unwrap()),
            params.max_user_va
        );
        assert_eq!(idx::u32(&buf, 0x50), 0x0008_8000);
        assert_eq!(idx::u32(&buf, 0x54), 0x0000_1000);
        assert_eq!(idx::u32(&buf, 0x58), 0x2504_10de);
        assert_eq!(idx::u32(&buf, 0x5c), 0x1525_10de);
        assert_eq!(idx::u32(&buf, 0x60), 0xa1);
        assert_eq!(buf[0x68], 0); // oorArch = X86_64 (NOT bIsPrimary!)
        assert_eq!(
            idx::u32(&buf, 0x344),
            crate::gpu::ga10x_gsp::HYPERVISOR_UNKNOWN
        );
        assert_eq!(buf[0x380], 1); // bIsPrimary at +0x380
        assert_eq!(
            u64::from_le_bytes(buf[0x398..0x3a0].try_into().unwrap()),
            0x1000
        );

        // Cross-check against `gsp_rpc::GspSetSystemInfo::decode` so all encoders agree.
        let decoded = crate::gpu::gsp_rpc::GspSetSystemInfo::decode(&buf).unwrap();
        assert_eq!(decoded.gpu_phys_addr, params.gpu_phys_addr);
        assert_eq!(decoded.gpu_phys_fb_addr, params.gpu_phys_fb_addr);
        assert_eq!(decoded.gpu_phys_inst_addr, params.gpu_phys_inst_addr);
        assert_eq!(
            decoded.notify_op_shared_surf_addr,
            params.notify_op_shared_surface_phys_addr
        );
        assert_eq!(decoded.max_user_va, params.max_user_va);
        assert_eq!(decoded.pci_config_mirror_base, 0x0008_8000);
        assert_eq!(decoded.pci_config_mirror_size, 0x0000_1000);
        assert_eq!(decoded.oor_arch, 0);
        assert_eq!(
            decoded.hypervisor_type,
            crate::gpu::ga10x_gsp::HYPERVISOR_UNKNOWN
        );
        assert!(decoded.is_primary);
        assert_eq!(decoded.host_page_size, params.host_page_size);
    }

    #[test]
    fn r580_static_info_decodes_ascii_and_binary_gid_and_rejects_malformed() {
        let expected_uuid: [u8; 16] = [
            0x00, 0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88, 0x99, 0xaa, 0xbb, 0xcc, 0xdd,
            0xee, 0xff,
        ];
        let gid_off = crate::gpu::ga10x_gsp::static_info::GID;

        let make_base = || {
            let mut buf = vec![0u8; GSP_STATIC_INFO_BYTES];
            buf[0x56c..0x56c + 8].copy_from_slice(b"RTX 3060");
            buf[0x5ac..0x5ac + 5].copy_from_slice(b"GA106");
            idx::put_u32(&mut buf, 0x6c0, 0xc1d0_0001);
            idx::put_u32(&mut buf, 0x6c8, 0x2080_0001);
            buf
        };

        // 1. Valid 16-byte binary GID.
        let mut bin_buf = make_base();
        idx::put_u32(&mut bin_buf, gid_off + 8, 16);
        bin_buf[gid_off + 12..gid_off + 28].copy_from_slice(&expected_uuid);
        let parsed_bin = GspStaticInfo::parse(&bin_buf).expect("valid 16-byte binary GID");
        assert_eq!(parsed_bin.gpu_uuid, expected_uuid);
        assert_eq!(&parsed_bin.gpu_name[..8], b"RTX 3060");
        assert_eq!(parsed_bin.internal_client, 0xc1d0_0001);
        assert_eq!(parsed_bin.internal_subdevice, 0x2080_0001);

        // 2. Valid ASCII GID ("GPU-00112233-4455-6677-8899-aabbccddeeff"), exact 40 bytes and NUL-terminated 41 bytes.
        let ascii = b"GPU-00112233-4455-6677-8899-aabbccddeeff";
        assert_eq!(ascii.len(), 40);
        let mut ascii_buf = make_base();
        idx::put_u32(&mut ascii_buf, gid_off + 8, 40);
        ascii_buf[gid_off + 12..gid_off + 12 + 40].copy_from_slice(ascii);
        let parsed_ascii = GspStaticInfo::parse(&ascii_buf).expect("valid 40-byte ASCII GID");
        assert_eq!(parsed_ascii.gpu_uuid, expected_uuid);
        assert_eq!(parsed_ascii, parsed_bin);

        // NUL-terminated length = 41 and uppercase hex yield the exact same 16-byte UUID.
        let ascii_upper = b"GPU-00112233-4455-6677-8899-AABBCCDDEEFF\0";
        let mut ascii_nul = make_base();
        idx::put_u32(&mut ascii_nul, gid_off + 8, ascii_upper.len() as u32);
        ascii_nul[gid_off + 12..gid_off + 12 + ascii_upper.len()].copy_from_slice(ascii_upper);
        let parsed_upper = GspStaticInfo::parse(&ascii_nul).expect("valid NUL-terminated ASCII");
        assert_eq!(parsed_upper.gpu_uuid, expected_uuid);

        // 3. Malformed GIDs must be rejected without mutating caller output.
        let bad_cases: &[(&[u8], u32)] = &[
            (&[], 0),
            (&expected_uuid[..15], 15),
            (&[0xaa; 17], 17),
            (b"CPU-00112233-4455-6677-8899-aabbccddeeff", 40),
            (b"GPU-00112233_4455-6677-8899-aabbccddeeff", 40),
            (b"GPU-00112233-4455-6677-8899-aabbccddeefg", 40),
            (b"GPU-00112233-4455-6677-8899-aabbccddeeffX", 41),
            (ascii, 257),
        ];
        let sentinel = GspStaticInfo {
            gpu_uuid: [0x5a; 16],
            gpu_name: [0x6b; 64],
            gpu_short_name: [0x7c; 64],
            chip_sub_rev: 0x3d,
            internal_client: 0xdead_beef,
            internal_subdevice: 0xcafe_babe,
        };
        assert_ne!(sentinel, parsed_bin);
        for &(bytes, len) in bad_cases {
            let mut bad = make_base();
            idx::put_u32(&mut bad, gid_off + 8, len);
            let copy_n = bytes.len().min(256);
            bad[gid_off + 12..gid_off + 12 + copy_n].copy_from_slice(&bytes[..copy_n]);
            let mut out = sentinel;
            assert!(
                !GspStaticInfo::parse_into(&bad, &mut out),
                "malformed GID len={len} must fail"
            );
            assert_eq!(out, sentinel);
        }
    }

    #[test]
    fn r620_u32_wrap_pad_advances_in_multiple_16_page_chunks_for_fragmented_rpc() {
        struct RecordingIo {
            cmd_head: u32,
            cmd_tail: u32,
            head_writes: std::vec::Vec<u32>,
        }
        impl RegisterIo for RecordingIo {
            fn read32(&mut self, offset: u32) -> Result<u32, NvStatus> {
                match offset {
                    NV_PGSP_QUEUE_HEAD_0 => Ok(self.cmd_head),
                    NV_PGSP_CMDQ_TAIL_0 => Ok(self.cmd_tail),
                    _ => Ok(0),
                }
            }
            fn write32(&mut self, offset: u32, value: u32) -> Result<(), NvStatus> {
                if offset == NV_PGSP_QUEUE_HEAD_0 {
                    self.cmd_head = value;
                    self.head_writes.push(value);
                }
                Ok(())
            }
        }

        let mut shared = vec![0u8; GSP_SHARED_QUEUE_BYTES_620];
        let mut scratch = vec![0u8; GSP_QUEUE_ELEM_SIZE_MAX_620];
        let mut nvdm_buf = vec![0u8; GSP_QUEUE_ELEM_SIZE_MAX_620];
        let mut io = RecordingIo {
            cmd_head: 0,
            cmd_tail: 0,
            head_writes: vec![],
        };
        let mut q = SysmemGspQueue::new();
        q.init_cmdq_620(&mut shared, &mut io).unwrap();
        io.head_writes.clear();

        // Empty 63-slot ring at head = tail = u32::MAX - 16 (2^32 - 17, 17 pages to wrap):
        // entries occupy slots 50..=62 and 0..=3; entry 18 reuses slot 0, so free = 17.
        let start = u32::MAX - 16;
        q.tx_write_ptr = start;
        q.tx_read_ptr = start;
        io.cmd_head = start;
        io.cmd_tail = start;
        assert_eq!(q.cmdq_free_slots_620(&mut io).unwrap(), 17);

        // 20-page fragmented RPC (two 10-page fragments) cannot fit without wrapping past u32::MAX.
        let max_rpc_bytes = 9 * MSG_PAGE_BYTES + 1024;
        let payload = vec![0x42u8; 2 * (max_rpc_bytes - RPC_HEADER_BYTES)];
        let err = q
            .send_rpc_fragmented_620_tracked(
                &mut shared,
                &mut scratch,
                &mut nvdm_buf,
                &mut io,
                0x4c,
                &payload,
                0,
                max_rpc_bytes,
                || {},
            )
            .unwrap_err();
        // Must emit legal 16-page + 1-page SEEN pad chunks across u32::MAX -> 0 and return retryable
        // busy without marking the RPC published or poisoning tx_broken.
        assert_eq!(err, (NvStatus(0x1a), false));
        assert!(!q.tx_broken);
        assert_eq!(q.tx_seq, 0);
        assert_eq!(q.tx_write_ptr, 0);
        assert_eq!(io.head_writes, vec![u32::MAX, 0]);

        let base = q.cmdq_off + MSGQ_ENTRY_OFF;
        let slot50 = base + (start % q.cmdq_count) as usize * MSG_PAGE_BYTES;
        let slot3 = base + (u32::MAX % q.cmdq_count) as usize * MSG_PAGE_BYTES;
        assert_eq!(idx::u32(&shared, slot50), MCTP_MAGIC_SEEN);
        assert_eq!(
            idx::u32(&shared, slot50 + 4),
            (15 * MSG_PAGE_BYTES + MSG_ELEM_HDR_620_NO_ENC) as u32
        );
        assert_eq!(idx::u32(&shared, slot3), MCTP_MAGIC_SEEN);
        assert_eq!(idx::u32(&shared, slot3 + 4), MSG_ELEM_HDR_620_NO_ENC as u32);

        // Once firmware consumes the two pad frames (tail = 0), retry publishes both 10-page fragments cleanly.
        io.cmd_tail = 0;
        let (seq, packets) = q
            .send_rpc_fragmented_620_tracked(
                &mut shared,
                &mut scratch,
                &mut nvdm_buf,
                &mut io,
                0x4c,
                &payload,
                0,
                max_rpc_bytes,
                || {},
            )
            .unwrap();
        assert_eq!((seq, packets), (0, 2));
        assert_eq!(q.tx_write_ptr, 20);
        assert_eq!(q.tx_seq, 2);

        // Partial free space before wrap (e.g. only 10 free slots while 17 remain to wrap):
        // advances by 10 pages first without publishing the RPC, then finishes after tail advances.
        let mut q2 = SysmemGspQueue::new();
        q2.init_cmdq_620(&mut shared, &mut io).unwrap();
        io.head_writes.clear();
        q2.tx_write_ptr = start;
        // 53 entries in flight (tail = start - 53): raw_free = 10, all 10 slots distinct before wrap.
        let busy_tail = start.wrapping_sub(53);
        q2.tx_read_ptr = busy_tail;
        io.cmd_head = start;
        io.cmd_tail = busy_tail;
        assert_eq!(q2.cmdq_free_slots_620(&mut io).unwrap(), 10);

        let err2 = q2
            .send_rpc_fragmented_620_tracked(
                &mut shared,
                &mut scratch,
                &mut nvdm_buf,
                &mut io,
                0x4c,
                &payload,
                0,
                max_rpc_bytes,
                || {},
            )
            .unwrap_err();
        assert_eq!(err2, (NvStatus(0x1a), false));
        assert!(!q2.tx_broken);
        assert_eq!(q2.tx_write_ptr, start.wrapping_add(10));
        assert_eq!(io.head_writes, vec![start.wrapping_add(10)]);

        // Firmware reclaims up to the new head -> next retry finishes the remaining 7-page pad to 0.
        io.cmd_tail = q2.tx_write_ptr;
        let err3 = q2
            .send_rpc_fragmented_620_tracked(
                &mut shared,
                &mut scratch,
                &mut nvdm_buf,
                &mut io,
                0x4c,
                &payload,
                0,
                max_rpc_bytes,
                || {},
            )
            .unwrap_err();
        assert_eq!(err3, (NvStatus(0x1a), false));
        assert_eq!(q2.tx_write_ptr, 0);
        io.cmd_tail = 0;
        let (seq2, pkts2) = q2
            .send_rpc_fragmented_620_tracked(
                &mut shared,
                &mut scratch,
                &mut nvdm_buf,
                &mut io,
                0x4c,
                &payload,
                0,
                max_rpc_bytes,
                || {},
            )
            .unwrap();
        assert_eq!((seq2, pkts2), (0, 2));
        assert_eq!(q2.tx_write_ptr, 20);
    }

    #[test]
    fn recv_undersized_scratch_keeps_r620_and_r580_queues_usable() {
        // --- R620 path ---
        let mut shared = vec![0u8; GSP_SHARED_QUEUE_BYTES_620];
        let mut io = DummyIo {
            cmd_head: 0,
            cmd_tail: 0,
            msg_head: 2,
            msg_tail: 0,
        };
        let mut q = SysmemGspQueue::new();
        q.init_cmdq_620(&mut shared, &mut io).unwrap();
        idx::put_u16(&mut shared, GSP_STATQ_OFFSET, 2);
        idx::put_u32(
            &mut shared,
            GSP_STATQ_OFFSET + 4,
            GSP_STATQ_BYTES_620 as u32,
        );
        idx::put_u32(&mut shared, GSP_STATQ_OFFSET + 8, MSG_PAGE_BYTES as u32);
        idx::put_u32(&mut shared, GSP_STATQ_OFFSET + 12, MSGQ_STATQ_MSG_COUNT_620);
        idx::put_u32(&mut shared, GSP_STATQ_OFFSET + 16, MSGQ_ENTRY_OFF as u32);
        assert_eq!(q.try_link_statq_620(&shared, &mut io), Ok(true));

        let nvdm_len = MSG_PAGE_BYTES + 64;
        let total_mctp = MSG_ELEM_HDR_620_NO_ENC + nvdm_len;
        let slot0 = q.statq_off + q.statq_entry_off;
        idx::put_u32(&mut shared, slot0, MCTP_MAGIC);
        idx::put_u32(&mut shared, slot0 + 4, total_mctp as u32);
        idx::put_u32(
            &mut shared,
            slot0 + 8,
            mctp_create_transport_header(1, 1, 0, 0, 0),
        );
        idx::put_u32(
            &mut shared,
            slot0 + 12,
            mctp_create_nvdm_header(NVDM_TYPE_RM_RPC),
        );
        idx::put_u32(&mut shared, slot0 + 16, nvdm_len as u32);
        shared[slot0 + MSG_ELEM_HDR_620_NO_ENC] = 0xaa;
        shared[slot0 + MSG_PAGE_BYTES + 10] = 0xbb;

        // 0-byte and 1-page scratch return NV_ERR_BUFFER_TOO_SMALL without setting rx_broken.
        let mut empty_scratch = [];
        assert_eq!(
            q.recv_one_620(&mut shared, &mut empty_scratch, &mut io, || {}, |_| {}),
            Err(NV_ERR_BUFFER_TOO_SMALL)
        );
        assert!(!q.rx_broken);
        assert_eq!(q.rx_read_ptr, 0);
        assert_eq!(idx::u32(&shared, slot0), MCTP_MAGIC);

        let mut one_page = vec![0u8; MSG_PAGE_BYTES];
        assert_eq!(
            q.recv_one_620(&mut shared, &mut one_page, &mut io, || {}, |_| {}),
            Err(NV_ERR_BUFFER_TOO_SMALL)
        );
        assert!(!q.rx_broken);
        assert_eq!(q.rx_read_ptr, 0);
        assert_eq!(idx::u32(&shared, slot0), MCTP_MAGIC);

        // Retry with 2-page scratch succeeds and preserves subsequent sends.
        let mut two_pages = vec![0u8; 2 * MSG_PAGE_BYTES];
        assert_eq!(
            q.recv_one_620(&mut shared, &mut two_pages, &mut io, || {}, |_| {}),
            Ok(Some((NVDM_TYPE_RM_RPC, nvdm_len)))
        );
        assert!(!q.rx_broken);
        assert_eq!(q.rx_read_ptr, 2);
        assert_eq!(two_pages[MSG_ELEM_HDR_620_NO_ENC], 0xaa);
        assert_eq!(two_pages[MSG_PAGE_BYTES + 10], 0xbb);
        assert!(q
            .send_nvdm_620(
                &mut shared,
                &mut two_pages,
                &mut io,
                NVDM_TYPE_RM_RPC,
                &[7; 16],
                || {}
            )
            .is_ok());

        // Malformed 2-page frame with 1-page scratch still fails closed with rx_broken=true.
        io.msg_head = 4;
        let slot2 = slot0 + 2 * MSG_PAGE_BYTES;
        idx::put_u32(&mut shared, slot2, 0xdead_beef);
        idx::put_u32(&mut shared, slot2 + 4, total_mctp as u32);
        assert_eq!(
            q.recv_one_620(&mut shared, &mut one_page, &mut io, || {}, |_| {}),
            Err(NvStatus(0x2f))
        );
        assert!(q.rx_broken);

        // --- R580 path ---
        let mut shared580 = vec![0u8; GSP_SHARED_QUEUE_BYTES];
        let mut q580 = SysmemGspQueue::new();
        q580.init_cmdq(&mut shared580).unwrap();
        idx::put_u32(&mut shared580, GSP_STATQ_OFFSET, 0);
        idx::put_u32(&mut shared580, GSP_STATQ_OFFSET + 4, GSP_STATQ_BYTES as u32);
        idx::put_u32(&mut shared580, GSP_STATQ_OFFSET + 8, MSG_PAGE_BYTES as u32);
        idx::put_u32(&mut shared580, GSP_STATQ_OFFSET + 12, MSGQ_MSG_COUNT);
        idx::put_u32(&mut shared580, GSP_STATQ_OFFSET + 16, 2); // write_ptr = 2 pending slots
        idx::put_u32(&mut shared580, GSP_STATQ_OFFSET + 20, MSGQ_FLAGS_SWAP_RX);
        idx::put_u32(
            &mut shared580,
            GSP_STATQ_OFFSET + 24,
            MSGQ_RX_HDR_OFF as u32,
        );
        idx::put_u32(&mut shared580, GSP_STATQ_OFFSET + 28, MSGQ_ENTRY_OFF as u32);
        assert_eq!(q580.try_link_statq(&shared580), Ok(true));

        let payload580 = vec![0x5cu8; MSG_PAGE_BYTES + 128];
        let rpc = RpcHeader::request(0x4c, payload580.len() as u32, 7, 0);
        let mut packed = vec![0u8; 2 * MSG_PAGE_BYTES];
        let (total_len, elem_count) = pack_message(&mut packed, 7, &rpc, &payload580).unwrap();
        assert_eq!(elem_count, 2);
        let stat0 = q580.statq_off + q580.statq_entry_off;
        shared580[stat0..stat0 + total_len].copy_from_slice(&packed[..total_len]);

        // 0-byte and 1-page scratch return NV_ERR_BUFFER_TOO_SMALL without setting rx_broken.
        assert_eq!(
            q580.recv_one_580(&mut shared580, &mut empty_scratch, || {}, |_| {}),
            Err(NV_ERR_BUFFER_TOO_SMALL)
        );
        assert!(!q580.rx_broken);
        assert_eq!(q580.rx_read_ptr, 0);

        assert_eq!(
            q580.recv_one_580(&mut shared580, &mut one_page, || {}, |_| {}),
            Err(NV_ERR_BUFFER_TOO_SMALL)
        );
        assert!(!q580.rx_broken);
        assert_eq!(q580.rx_read_ptr, 0);

        // Retry with 2-page scratch receives the full R580 message cleanly.
        let mut two_pages_580 = vec![0u8; 2 * MSG_PAGE_BYTES];
        let (got_seq, got_rpc, got_len) = q580
            .recv_one_580(&mut shared580, &mut two_pages_580, || {}, |_| {})
            .unwrap()
            .unwrap();
        assert_eq!(got_seq, 7);
        assert_eq!(got_rpc.function, 0x4c);
        assert_eq!(got_len, payload580.len());
        assert!(!q580.rx_broken);
        assert_eq!(q580.rx_read_ptr, 2);

        // Invalid elem_count (0) in R580 still fails closed with rx_broken=true.
        idx::put_u32(&mut shared580, GSP_STATQ_OFFSET + 16, 3);
        let stat2 = stat0 + 2 * MSG_PAGE_BYTES;
        idx::put_u32(&mut shared580, stat2 + 0x28, 0);
        assert_eq!(
            q580.recv_one_580(&mut shared580, &mut one_page, || {}, |_| {}),
            Err(NvStatus(0x2f))
        );
        assert!(q580.rx_broken);
    }

    #[test]
    fn r620_tx_head_write_failure_quarantines_tx_for_send_and_wrap_pad() {
        struct FailHeadWriteIo {
            cmd_head: u32,
            cmd_tail: u32,
            fail_head_write: bool,
            head_write_attempts: usize,
        }
        impl RegisterIo for FailHeadWriteIo {
            fn read32(&mut self, offset: u32) -> Result<u32, NvStatus> {
                match offset {
                    NV_PGSP_QUEUE_HEAD_0 => Ok(self.cmd_head),
                    NV_PGSP_CMDQ_TAIL_0 => Ok(self.cmd_tail),
                    _ => Ok(0),
                }
            }
            fn write32(&mut self, offset: u32, value: u32) -> Result<(), NvStatus> {
                if offset == NV_PGSP_QUEUE_HEAD_0 {
                    self.head_write_attempts += 1;
                    if self.fail_head_write {
                        return Err(NvStatus(0x40));
                    }
                    self.cmd_head = value;
                }
                Ok(())
            }
        }

        let mut shared = vec![0u8; GSP_SHARED_QUEUE_BYTES_620];
        let mut scratch = vec![0u8; GSP_QUEUE_ELEM_SIZE_MAX_620];
        let mut nvdm_buf = vec![0u8; GSP_QUEUE_ELEM_SIZE_MAX_620];

        // 1. Direct send_nvdm_620 head-write failure sets tx_broken=true and blocks retries.
        let mut io = FailHeadWriteIo {
            cmd_head: 0,
            cmd_tail: 0,
            fail_head_write: false,
            head_write_attempts: 0,
        };
        let mut q = SysmemGspQueue::new();
        q.init_cmdq_620(&mut shared, &mut io).unwrap();
        io.head_write_attempts = 0;
        io.fail_head_write = true;

        assert_eq!(
            q.send_nvdm_620(
                &mut shared,
                &mut scratch,
                &mut io,
                NVDM_TYPE_RM_RPC,
                &[1; 16],
                || {}
            ),
            Err(NvStatus(0x40))
        );
        assert!(q.tx_broken);
        assert_eq!(q.tx_write_ptr, 0);
        assert_eq!(io.head_write_attempts, 1);

        // Retry after head write failure must fail closed immediately without touching MMIO.
        io.fail_head_write = false;
        assert_eq!(
            q.send_nvdm_620(
                &mut shared,
                &mut scratch,
                &mut io,
                NVDM_TYPE_RM_RPC,
                &[2; 16],
                || {}
            ),
            Err(NvStatus(0x40))
        );
        assert_eq!(io.head_write_attempts, 1);

        // 2. Fragmented send where fragment 0's head write fails: tx_broken=true AND published=true.
        q.init_cmdq_620(&mut shared, &mut io).unwrap();
        io.fail_head_write = true;
        let frag_err = q
            .send_rpc_fragmented_620_tracked(
                &mut shared,
                &mut scratch,
                &mut nvdm_buf,
                &mut io,
                0x4c,
                &[0x33; 600],
                0,
                256,
                || {},
            )
            .unwrap_err();
        assert_eq!(frag_err, (NvStatus(0x40), true));
        assert!(q.tx_broken);

        // 3. Wrap-pad head write failure sets tx_broken=true and reports published=false for RPC.
        io.fail_head_write = false;
        q.init_cmdq_620(&mut shared, &mut io).unwrap();
        q.tx_write_ptr = u32::MAX;
        q.tx_read_ptr = u32::MAX;
        io.cmd_head = u32::MAX;
        io.cmd_tail = u32::MAX;
        io.fail_head_write = true;
        let wrap_payload = vec![0x5au8; 4 * MSG_PAGE_BYTES + 128];
        let wrap_err = q
            .send_rpc_fragmented_620_tracked(
                &mut shared,
                &mut scratch,
                &mut nvdm_buf,
                &mut io,
                0x4c,
                &wrap_payload,
                0,
                wrap_payload.len(),
                || {},
            )
            .unwrap_err();
        assert_eq!(wrap_err, (NvStatus(0x40), false));
        assert!(q.tx_broken);
        assert_eq!(q.tx_write_ptr, u32::MAX);
    }

    #[test]
    fn try_link_statq_refuses_relink_while_rx_broken() {
        struct CountTailIo {
            msg_head: u32,
            msg_tail: u32,
            tail_writes: usize,
        }
        impl RegisterIo for CountTailIo {
            fn read32(&mut self, offset: u32) -> Result<u32, NvStatus> {
                match offset {
                    NV_PGSP_MSGQ_HEAD_0 => Ok(self.msg_head),
                    NV_PGSP_MSGQ_TAIL_0 => Ok(self.msg_tail),
                    _ => Ok(0),
                }
            }
            fn write32(&mut self, offset: u32, value: u32) -> Result<(), NvStatus> {
                if offset == NV_PGSP_MSGQ_TAIL_0 {
                    self.tail_writes += 1;
                    self.msg_tail = value;
                }
                Ok(())
            }
        }

        let mut shared = vec![0u8; GSP_SHARED_QUEUE_BYTES_620];
        let mut scratch = vec![0u8; GSP_QUEUE_ELEM_SIZE_MAX_620];
        let mut io = CountTailIo {
            msg_head: 1,
            msg_tail: 0,
            tail_writes: 0,
        };
        let mut q = SysmemGspQueue::new();
        q.init_cmdq_620(&mut shared, &mut io).unwrap();
        idx::put_u16(&mut shared, GSP_STATQ_OFFSET, 2);
        idx::put_u32(
            &mut shared,
            GSP_STATQ_OFFSET + 4,
            GSP_STATQ_BYTES_620 as u32,
        );
        idx::put_u32(&mut shared, GSP_STATQ_OFFSET + 8, MSG_PAGE_BYTES as u32);
        idx::put_u32(&mut shared, GSP_STATQ_OFFSET + 12, MSGQ_STATQ_MSG_COUNT_620);
        idx::put_u32(&mut shared, GSP_STATQ_OFFSET + 16, MSGQ_ENTRY_OFF as u32);
        assert_eq!(q.try_link_statq_620(&shared, &mut io), Ok(true));
        assert_eq!(io.tail_writes, 1);

        // Poison RX via malformed frame.
        let bad_off = q.statq_off + q.statq_entry_off;
        idx::put_u32(&mut shared, bad_off, 0xdead_beef);
        idx::put_u32(&mut shared, bad_off + 4, MSG_ELEM_HDR_620_NO_ENC as u32);
        assert_eq!(
            q.recv_one_620(&mut shared, &mut scratch, &mut io, || {}, |_| {}),
            Err(NvStatus(0x2f))
        );
        assert!(q.rx_broken);

        // try_link_statq_620 must fail closed immediately without touching NV_PGSP_MSGQ_TAIL_0
        // or clearing rx_broken.
        assert_eq!(q.try_link_statq_620(&shared, &mut io), Err(NvStatus(0x2f)));
        assert!(q.rx_broken);
        assert_eq!(io.tail_writes, 1);

        // Only full reinitialization clears rx_broken and permits linking a fresh queue.
        q.init_cmdq_620(&mut shared, &mut io).unwrap();
        assert!(!q.rx_broken);
        assert_eq!(q.try_link_statq_620(&shared, &mut io), Ok(true));
        assert_eq!(io.tail_writes, 2);

        // R580 try_link_statq also refuses relink while rx_broken is set.
        let mut shared580 = vec![0u8; GSP_SHARED_QUEUE_BYTES];
        let mut q580 = SysmemGspQueue::new();
        q580.init_cmdq(&mut shared580).unwrap();
        idx::put_u32(&mut shared580, GSP_STATQ_OFFSET, 0);
        idx::put_u32(&mut shared580, GSP_STATQ_OFFSET + 4, GSP_STATQ_BYTES as u32);
        idx::put_u32(&mut shared580, GSP_STATQ_OFFSET + 8, MSG_PAGE_BYTES as u32);
        idx::put_u32(&mut shared580, GSP_STATQ_OFFSET + 12, MSGQ_MSG_COUNT);
        idx::put_u32(&mut shared580, GSP_STATQ_OFFSET + 16, 1);
        idx::put_u32(&mut shared580, GSP_STATQ_OFFSET + 20, MSGQ_FLAGS_SWAP_RX);
        idx::put_u32(
            &mut shared580,
            GSP_STATQ_OFFSET + 24,
            MSGQ_RX_HDR_OFF as u32,
        );
        idx::put_u32(&mut shared580, GSP_STATQ_OFFSET + 28, MSGQ_ENTRY_OFF as u32);
        assert_eq!(q580.try_link_statq(&shared580), Ok(true));
        let stat0 = q580.statq_off + q580.statq_entry_off;
        idx::put_u32(&mut shared580, stat0 + 0x28, 0);
        assert_eq!(
            q580.recv_one_580(&mut shared580, &mut scratch, || {}, |_| {}),
            Err(NvStatus(0x2f))
        );
        assert!(q580.rx_broken);
        assert_eq!(q580.try_link_statq(&shared580), Err(NvStatus(0x2f)));
        assert!(q580.rx_broken);
    }

    #[test]
    fn init_cmdq_620_reset_failure_preserves_quarantine_and_state() {
        struct FailResetIo {
            cmd_head: u32,
            cmd_tail: u32,
            fail_head_write: bool,
            head_write_attempts: usize,
        }
        impl RegisterIo for FailResetIo {
            fn read32(&mut self, offset: u32) -> Result<u32, NvStatus> {
                match offset {
                    NV_PGSP_QUEUE_HEAD_0 => Ok(self.cmd_head),
                    NV_PGSP_CMDQ_TAIL_0 => Ok(self.cmd_tail),
                    _ => Ok(0),
                }
            }
            fn write32(&mut self, offset: u32, value: u32) -> Result<(), NvStatus> {
                if offset == NV_PGSP_QUEUE_HEAD_0 {
                    self.head_write_attempts += 1;
                    if self.fail_head_write {
                        return Err(NvStatus(0x40));
                    }
                    self.cmd_head = value;
                }
                Ok(())
            }
        }

        let mut shared = vec![0u8; GSP_SHARED_QUEUE_BYTES_620];
        let mut scratch = vec![0u8; GSP_QUEUE_ELEM_SIZE_MAX_620];
        let mut io = FailResetIo {
            cmd_head: 0,
            cmd_tail: 0,
            fail_head_write: false,
            head_write_attempts: 0,
        };
        let mut q = SysmemGspQueue::new();
        q.init_cmdq_620(&mut shared, &mut io).unwrap();

        // Publish one frame into slot 0 (device head=1, tail=0), then fail the next TX head write
        // so TX is quarantined with unread slot 0 still live on the device.
        q.send_nvdm_620(
            &mut shared,
            &mut scratch,
            &mut io,
            NVDM_TYPE_RM_RPC,
            &[0xaa; 16],
            || {},
        )
        .unwrap();
        assert_eq!(q.tx_write_ptr, 1);
        assert_eq!(io.cmd_head, 1);
        assert_eq!(io.cmd_tail, 0);

        let slot0_off = q.cmdq_off + MSGQ_ENTRY_OFF;
        let slot0_snapshot = shared[slot0_off..slot0_off + 64].to_vec();

        io.fail_head_write = true;
        assert_eq!(
            q.send_nvdm_620(
                &mut shared,
                &mut scratch,
                &mut io,
                NVDM_TYPE_RM_RPC,
                &[0xbb; 16],
                || {},
            ),
            Err(NvStatus(0x40))
        );
        assert!(q.tx_broken);

        // Set non-zero auxiliary state and a stale reply record to verify none of them are wiped.
        q.rx_broken = true;
        q.tx_read_ptr = 0;
        q.rx_write_ptr = 5;
        q.rx_read_ptr = 3;
        q.tx_seq = 9;
        q.rx_seq = 11;
        q.gmc_seq = 13;
        q.statq_linked = true;
        q.record_stale_request(0x4c, 7, 8, true);
        let state_before = q;

        // Failed init_cmdq_620 must keep the queue quarantined and all cursors/stale state intact.
        assert_eq!(q.init_cmdq_620(&mut shared, &mut io), Err(NvStatus(0x40)));
        assert_eq!(q, state_before);
        assert!(q.tx_broken);
        assert!(q.rx_broken);
        assert_eq!(q.tx_write_ptr, 1);
        assert_eq!(q.tx_read_ptr, 0);
        assert_eq!(shared[slot0_off..slot0_off + 64], slot0_snapshot);

        // Even if MMIO recovers, sending must still fail closed without overwriting unread slot 0.
        io.fail_head_write = false;
        let attempts_before = io.head_write_attempts;
        assert_eq!(
            q.send_nvdm_620(
                &mut shared,
                &mut scratch,
                &mut io,
                NVDM_TYPE_RM_RPC,
                &[0xcc; 16],
                || {},
            ),
            Err(NvStatus(0x40))
        );
        assert_eq!(io.head_write_attempts, attempts_before);
        assert_eq!(shared[slot0_off..slot0_off + 64], slot0_snapshot);

        // Once the device head reset write succeeds, state is zeroed and quarantine is cleared.
        q.init_cmdq_620(&mut shared, &mut io).unwrap();
        assert_eq!(io.cmd_head, 0);
        assert!(q.cmdq_inited);
        assert!(!q.tx_broken);
        assert!(!q.rx_broken);
        assert_eq!(q.tx_write_ptr, 0);
        assert_eq!(q.tx_read_ptr, 0);
        assert_eq!(q.rx_write_ptr, 0);
        assert_eq!(q.rx_read_ptr, 0);
        assert_eq!(q.tx_seq, 0);
        assert_eq!(q.rx_seq, 0);
        assert_eq!(q.gmc_seq, 0);
        assert!(!q.statq_linked);
        assert!(!q.consume_stale_reply(&RpcHeader::request(func::CONTINUATION_RECORD, 0, 8, 0), 0));

        // Failed init_cmdq_620 on a previously healthy queue must quarantine TX so stale cursors
        // cannot be published after an uncertain head reset.
        q.send_nvdm_620(
            &mut shared,
            &mut scratch,
            &mut io,
            NVDM_TYPE_RM_RPC,
            &[0xdd; 16],
            || {},
        )
        .unwrap();
        assert_eq!(q.tx_write_ptr, 1);
        io.fail_head_write = true;
        assert_eq!(q.init_cmdq_620(&mut shared, &mut io), Err(NvStatus(0x40)));
        assert!(q.tx_broken);
        assert_eq!(q.tx_write_ptr, 1);
        io.fail_head_write = false;
        assert_eq!(
            q.send_nvdm_620(
                &mut shared,
                &mut scratch,
                &mut io,
                NVDM_TYPE_RM_RPC,
                &[0xee; 16],
                || {},
            ),
            Err(NvStatus(0x40))
        );

        // Fresh uninitialized queue must refuse R620 sends until init_cmdq_620 succeeds, and
        // repeated try_link_statq_620 on a healthy linked queue must preserve RX cursors.
        let mut fresh = SysmemGspQueue::new();
        assert!(!fresh.cmdq_inited);
        assert_eq!(
            fresh.send_nvdm_620(
                &mut shared,
                &mut scratch,
                &mut io,
                NVDM_TYPE_RM_RPC,
                &[0x11; 8],
                || {},
            ),
            Err(NvStatus(0x40))
        );
        fresh.init_cmdq_620(&mut shared, &mut io).unwrap();
        idx::put_u16(&mut shared, GSP_STATQ_OFFSET, MSGQ_VERSION_MAJOR_620);
        idx::put_u32(
            &mut shared,
            GSP_STATQ_OFFSET + 4,
            GSP_STATQ_BYTES_620 as u32,
        );
        idx::put_u32(&mut shared, GSP_STATQ_OFFSET + 8, MSG_PAGE_BYTES as u32);
        idx::put_u32(
            &mut shared,
            GSP_STATQ_OFFSET + 12,
            ((GSP_STATQ_BYTES_620 - MSGQ_ENTRY_OFF) / MSG_PAGE_BYTES) as u32,
        );
        idx::put_u32(&mut shared, GSP_STATQ_OFFSET + 16, MSGQ_ENTRY_OFF as u32);
        assert_eq!(fresh.try_link_statq_620(&shared, &mut io), Ok(true));
        fresh.rx_read_ptr = 7;
        fresh.rx_write_ptr = 9;
        assert_eq!(fresh.try_link_statq_620(&shared, &mut io), Ok(true));
        assert_eq!(fresh.rx_read_ptr, 7);
        assert_eq!(fresh.rx_write_ptr, 9);
    }

    #[test]
    fn recv_one_580_malformed_multi_page_header_fails_closed_before_scratch_check() {
        let setup_queue = || {
            let mut shared = vec![0u8; GSP_SHARED_QUEUE_BYTES];
            let mut q = SysmemGspQueue::new();
            q.init_cmdq(&mut shared).unwrap();
            idx::put_u32(&mut shared, GSP_STATQ_OFFSET, 0);
            idx::put_u32(&mut shared, GSP_STATQ_OFFSET + 4, GSP_STATQ_BYTES as u32);
            idx::put_u32(&mut shared, GSP_STATQ_OFFSET + 8, MSG_PAGE_BYTES as u32);
            idx::put_u32(&mut shared, GSP_STATQ_OFFSET + 12, MSGQ_MSG_COUNT);
            idx::put_u32(&mut shared, GSP_STATQ_OFFSET + 16, 2); // 2 pending pages
            idx::put_u32(&mut shared, GSP_STATQ_OFFSET + 20, MSGQ_FLAGS_SWAP_RX);
            idx::put_u32(&mut shared, GSP_STATQ_OFFSET + 24, MSGQ_RX_HDR_OFF as u32);
            idx::put_u32(&mut shared, GSP_STATQ_OFFSET + 28, MSGQ_ENTRY_OFF as u32);
            assert_eq!(q.try_link_statq(&shared), Ok(true));
            (shared, q)
        };

        let payload = vec![0x5cu8; MSG_PAGE_BYTES + 128];
        let rpc = RpcHeader::request(0x4c, payload.len() as u32, 7, 0);
        let mut packed = vec![0u8; 2 * MSG_PAGE_BYTES];
        let (total_len, elem_count) = pack_message(&mut packed, 7, &rpc, &payload).unwrap();
        assert_eq!(elem_count, 2);

        // 1. 2-page pending frame with bad RPC signature + 1-page scratch fails closed immediately
        //    with NvStatus(0x2f) and rx_broken=true instead of NV_ERR_BUFFER_TOO_SMALL.
        let (mut shared_bad_sig, mut q_bad_sig) = setup_queue();
        let stat0 = q_bad_sig.statq_off + q_bad_sig.statq_entry_off;
        shared_bad_sig[stat0..stat0 + total_len].copy_from_slice(&packed[..total_len]);
        // Corrupt RpcHeader.signature (+0x30 + 0x04 = +0x34).
        idx::put_u32(
            &mut shared_bad_sig,
            stat0 + MSG_ELEM_HEADER_BYTES + 4,
            0xdead_beef,
        );
        let mut one_page = vec![0u8; MSG_PAGE_BYTES];
        assert_eq!(
            q_bad_sig.recv_one_580(&mut shared_bad_sig, &mut one_page, || {}, |_| {}),
            Err(NvStatus(0x2f))
        );
        assert!(q_bad_sig.rx_broken);
        assert_eq!(q_bad_sig.rx_read_ptr, 0);
        // Quarantined RX must also block subsequent sends.
        let mut tx_scratch = vec![0u8; MSG_PAGE_BYTES];
        assert_eq!(
            q_bad_sig.send_one_580_tracked(
                &mut shared_bad_sig,
                &mut tx_scratch,
                0x4c,
                &[1; 8],
                0,
                || Ok(()),
                || {},
            ),
            Err((NvStatus(0x40), false))
        );

        // 2a. Valid 2-page pending frame carrying a 32-byte RPC header (extra reserved element
        //     page, allowed by stock/ga10x_gsp) stays retryable on 1-page scratch and succeeds
        //     once 2-page scratch is supplied, advancing rx_read_ptr by elem_count (2).
        let (mut shared_extra_page, mut q_extra_page) = setup_queue();
        let rpc_small = RpcHeader::request(0x4c, 0, 7, 0);
        let mut packed_small = vec![0u8; 2 * MSG_PAGE_BYTES];
        let (small_len, small_elems) = pack_message(&mut packed_small, 7, &rpc_small, &[]).unwrap();
        assert_eq!(small_elems, 1);
        // Reserve 2 element pages for the 1-page message (+0x28 = elem_count, +0x20 = checksum).
        idx::put_u32(&mut packed_small, 0x28, 2);
        let old_csum = idx::u32(&packed_small, 0x20);
        idx::put_u32(&mut packed_small, 0x20, old_csum ^ 1 ^ 2);
        let _ = small_len;
        shared_extra_page[stat0..stat0 + 2 * MSG_PAGE_BYTES].copy_from_slice(&packed_small);
        assert_eq!(
            q_extra_page.recv_one_580(&mut shared_extra_page, &mut one_page, || {}, |_| {}),
            Err(NV_ERR_BUFFER_TOO_SMALL)
        );
        assert!(!q_extra_page.rx_broken);
        let mut two_pages_ok = vec![0u8; 2 * MSG_PAGE_BYTES];
        let mut rx_synced = 0usize;
        let received = q_extra_page
            .recv_one_580(
                &mut shared_extra_page,
                &mut two_pages_ok,
                || {},
                |_| rx_synced += 1,
            )
            .unwrap()
            .expect("extra-page R580 reply must succeed");
        assert_eq!(received.1.function, 0x4c);
        assert_eq!(q_extra_page.rx_read_ptr, 2);
        assert_eq!(rx_synced, 1);

        // 2b. 2-page pending frame whose declared RpcHeader.length exceeds its 2 reserved pages
        //     (total > frame_bytes) + 1-page scratch fails closed immediately.
        let (mut shared_bad_len, mut q_bad_len) = setup_queue();
        shared_bad_len[stat0..stat0 + total_len].copy_from_slice(&packed[..total_len]);
        idx::put_u32(
            &mut shared_bad_len,
            stat0 + MSG_ELEM_HEADER_BYTES + 8,
            (2 * MSG_PAGE_BYTES) as u32,
        );
        assert_eq!(
            q_bad_len.recv_one_580(&mut shared_bad_len, &mut one_page, || {}, |_| {}),
            Err(NvStatus(0x2f))
        );
        assert!(q_bad_len.rx_broken);
        assert_eq!(q_bad_len.rx_read_ptr, 0);

        // 3. Valid 2-page header with corrupted second-page payload remains retryable on 1-page
        //    scratch and fails full-frame checksum verification once copied into 2-page scratch.
        let (mut shared_bad_csum, mut q_bad_csum) = setup_queue();
        shared_bad_csum[stat0..stat0 + total_len].copy_from_slice(&packed[..total_len]);
        shared_bad_csum[stat0 + MSG_PAGE_BYTES + 16] ^= 0xff;
        assert_eq!(
            q_bad_csum.recv_one_580(&mut shared_bad_csum, &mut one_page, || {}, |_| {}),
            Err(NV_ERR_BUFFER_TOO_SMALL)
        );
        assert!(!q_bad_csum.rx_broken);
        let mut two_pages = vec![0u8; 2 * MSG_PAGE_BYTES];
        assert_eq!(
            q_bad_csum.recv_one_580(&mut shared_bad_csum, &mut two_pages, || {}, |_| {}),
            Err(NvStatus(0x2f))
        );
        assert!(q_bad_csum.rx_broken);
    }
}
