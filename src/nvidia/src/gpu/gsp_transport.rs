//! GSP-RM 580.178.04 page-ring queue transport and boot/RPC session driver
//! for Turing, Ampere, Ada, Hopper, and Blackwell.
//!
//! Combines `gsp_rpc` (`NV_PGSP_QUEUE_HEAD/TAIL`, `GSP_MSG_QUEUE_ELEMENT` framing,
//! XOR checksum, `RpcHeader`, `BootPhase`) and `gsp_sequencer` (`GSP_RUN_CPU_SEQUENCER`)
//! into a `no_std`, zero-allocation ring transport over `RegisterIo`.

use crate::gpu::chip_arch::{ArchFamily, BootId, ChipProfile};
use crate::gpu::gsp_boot::{
    bootstrap_riscv_os_early, calculate_wpr_heap_size, init_wpr_meta_gb10b, init_wpr_meta_gh100,
    init_wpr_meta_tu102, page_run_bytes, Gh100WprInputs, GspBootstrapClass, GspFirmwareChipFamily,
    GspFwWprMeta, GspRadix3Layout, GspRiscvBootstrapArgs, PageRun, Tu102WprInputs,
};
use crate::gpu::gsp_image::{accepted_fw_versions, GspFirmware};
use crate::gpu::gsp_rpc::{
    cmdq_head_reg, event, func, msgq_head_reg, pack_message, pack_message_620, unpack_message,
    unpack_message_620, BootPhase, ContinuationAssembler, ContinuationSplitter, Error,
    GspAbiVersion, GspPostNocatRecord, RpcHeader, MSG_ELEM_HDR_620_NO_ENC, MSG_ELEM_HEADER_BYTES,
    MSG_PAGE_BYTES, NVDM_TYPE_RM_RPC, NV_PGSP_CMDQ_TAIL_0, NV_PGSP_MSGQ_TAIL_0,
    NV_PGSP_QUEUE_HEAD_0, RPC_HEADER_BYTES,
};
use crate::gpu::gsp_sequencer::{execute_rpc_sequencer, SequencerHost};
use crate::gpu::registers::RegisterIo;
use crate::le::idx;
use nv_rs_abi::NvStatus;

/// Default queue index (`0`, primary CPU↔GSP RPC channel).
pub const PRIMARY_QUEUE_ID: u32 = 0;
/// `NV_PGSP_FALCON_MAILBOX0` BAR0 boot handoff register (low 32 bits of WPR2/LIBOS metadata DMA).
pub const NV_PGSP_FALCON_MAILBOX0: u32 = 0x0011_0040;
/// `NV_PGSP_FALCON_MAILBOX1` BAR0 boot handoff register (high 32 bits of WPR2/LIBOS metadata DMA).
pub const NV_PGSP_FALCON_MAILBOX1: u32 = 0x0011_0044;

/// Page-ring queue indices matching `NV_PGSP_QUEUE_HEAD`/`TAIL` (`_nv034199rm`/`_nv041429rm`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RingIndices {
    pub ring_pages: u32,
    pub tx_head: u32,
    pub rx_tail: u32,
    pub next_seq: u32,
    pub phase: BootPhase,
}

impl RingIndices {
    pub const fn new(ring_pages: u32) -> Self {
        Self {
            ring_pages,
            tx_head: 0,
            rx_tail: 0,
            next_seq: 0,
            phase: BootPhase::Reset,
        }
    }

    /// Number of free pages in the TX command ring given GSP's current `cmdq_tail`.
    pub const fn tx_free_pages(&self, cmdq_tail: u32) -> u32 {
        if self.ring_pages <= 1 {
            return 0;
        }
        let h = self.tx_head % self.ring_pages;
        let t = cmdq_tail % self.ring_pages;
        let used = if h >= t {
            h - t
        } else {
            self.ring_pages - t + h
        };
        self.ring_pages - 1 - used
    }

    /// Number of unread pages in the RX status/event ring given GSP's current `msgq_head`.
    pub const fn rx_pending_pages(&self, msgq_head: u32) -> u32 {
        if self.ring_pages == 0 {
            return 0;
        }
        let h = msgq_head % self.ring_pages;
        let t = self.rx_tail % self.ring_pages;
        if h >= t {
            h - t
        } else {
            self.ring_pages - t + h
        }
    }
}

/// Writes `bytes` into a page-ring buffer starting at `start_page` with wrap-around.
pub fn write_ring_pages(
    ring: &mut [u8],
    ring_pages: u32,
    start_page: u32,
    bytes: &[u8],
) -> Result<u32, Error> {
    let total_ring_bytes = (ring_pages as usize)
        .checked_mul(MSG_PAGE_BYTES)
        .ok_or(Error::BadLength)?;
    if ring.len() < total_ring_bytes || ring_pages == 0 {
        return Err(Error::BufferTooSmall);
    }
    let pages = bytes.len().div_ceil(MSG_PAGE_BYTES) as u32;
    if pages == 0 || pages >= ring_pages {
        return Err(Error::QueueFull);
    }
    let mut rem = bytes;
    let mut page = start_page % ring_pages;
    while !rem.is_empty() {
        let base = (page as usize) * MSG_PAGE_BYTES;
        let chunk = rem.len().min(MSG_PAGE_BYTES);
        idx::copy(&mut ring[base..base + chunk], &rem[..chunk]);
        if chunk < MSG_PAGE_BYTES {
            for b in &mut ring[base + chunk..base + MSG_PAGE_BYTES] {
                *b = core::hint::black_box(0);
            }
        }
        rem = &rem[chunk..];
        page = (page + 1) % ring_pages;
    }
    Ok((start_page + pages) % ring_pages)
}

/// Reads `pages` contiguous logical pages from a wrap-around page-ring buffer into `out`.
pub fn read_ring_pages(
    ring: &[u8],
    ring_pages: u32,
    start_page: u32,
    pages: u32,
    out: &mut [u8],
) -> Result<usize, Error> {
    let total_bytes = (pages as usize)
        .checked_mul(MSG_PAGE_BYTES)
        .ok_or(Error::BadLength)?;
    if ring_pages == 0 || pages > ring_pages || out.len() < total_bytes {
        return Err(Error::BufferTooSmall);
    }
    let mut page = start_page % ring_pages;
    for i in 0..(pages as usize) {
        let src_base = (page as usize) * MSG_PAGE_BYTES;
        let dst_base = i * MSG_PAGE_BYTES;
        if src_base + MSG_PAGE_BYTES > ring.len() {
            return Err(Error::BufferTooSmall);
        }
        idx::copy(
            &mut out[dst_base..dst_base + MSG_PAGE_BYTES],
            &ring[src_base..src_base + MSG_PAGE_BYTES],
        );
        page = (page + 1) % ring_pages;
    }
    Ok(total_bytes)
}

/// Packs an outbound RPC request into `cmdq_ring`, rings `NV_PGSP_QUEUE_HEAD(queue_id)`,
/// and advances `indices.tx_head`, `indices.next_seq`, and `indices.phase`.
#[allow(clippy::too_many_arguments)]
pub fn send_rpc(
    io: &mut impl RegisterIo,
    indices: &mut RingIndices,
    queue_id: u32,
    cmdq_ring: &mut [u8],
    scratch: &mut [u8],
    function: u32,
    payload: &[u8],
    gfid: u32,
) -> Result<u32, NvStatus> {
    send_packed(
        io,
        indices,
        queue_id,
        cmdq_ring,
        scratch,
        function,
        payload,
        gfid,
        pack_message,
    )
}

/// Polls `NV_PGSP_MSGQ_HEAD(queue_id)`, reads and verifies the next incoming message from
/// `msgq_ring` into `scratch`, advances `NV_PGSP_MSGQ_TAIL(queue_id)`, and returns
/// `Some((seq_num, RpcHeader, payload_len))` where the payload resides in
/// `scratch[MSG_ELEM_HEADER_BYTES + RPC_HEADER_BYTES .. MSG_ELEM_HEADER_BYTES + rpc.length]`.
pub fn recv_rpc(
    io: &mut impl RegisterIo,
    indices: &mut RingIndices,
    queue_id: u32,
    msgq_ring: &mut [u8],
    scratch: &mut [u8],
) -> Result<Option<(u32, RpcHeader, usize)>, NvStatus> {
    recv_framed(
        io,
        indices,
        queue_id,
        msgq_ring,
        scratch,
        // `elem_count` at +0x28 of the first page
        |first| {
            Ok(u32::from_le_bytes([
                first[0x28],
                first[0x29],
                first[0x2a],
                first[0x2b],
            ]))
        },
        |frame| unpack_message(frame).map(|(seq, rpc, payload)| (seq, rpc, payload.len())),
    )
}

/// 620.70.06 MCTP+NVDM outbound RPC send (`GspMsgQueueSendCommand` with `NVDM_TYPE_RM_RPC = 0x25`).
#[allow(clippy::too_many_arguments)]
pub fn send_rpc_620(
    io: &mut impl RegisterIo,
    indices: &mut RingIndices,
    queue_id: u32,
    cmdq_ring: &mut [u8],
    scratch: &mut [u8],
    function: u32,
    payload: &[u8],
    gfid: u32,
) -> Result<u32, NvStatus> {
    send_packed(
        io,
        indices,
        queue_id,
        cmdq_ring,
        scratch,
        function,
        payload,
        gfid,
        |scratch, _seq, rpc, payload| {
            pack_message_620(scratch, NVDM_TYPE_RM_RPC, rpc, payload, false, None)
        },
    )
}

/// 620.70.06 MCTP+NVDM inbound RPC receive (`GspMsgQueueReceiveStatus`).
///
/// Payload resides in `scratch[MSG_ELEM_HDR_620_NO_ENC + RPC_HEADER_BYTES .. MSG_ELEM_HDR_620_NO_ENC + rpc.length]`.
pub fn recv_rpc_620(
    io: &mut impl RegisterIo,
    indices: &mut RingIndices,
    queue_id: u32,
    msgq_ring: &mut [u8],
    scratch: &mut [u8],
) -> Result<Option<(u8, RpcHeader, usize)>, NvStatus> {
    recv_framed(
        io,
        indices,
        queue_id,
        msgq_ring,
        scratch,
        |first| {
            // 620.70.06: `mctpPayloadSize` at +0x04 determines element count.
            let mctp_size = u32::from_le_bytes([first[4], first[5], first[6], first[7]]) as usize;
            if mctp_size < MSG_ELEM_HDR_620_NO_ENC {
                return Err(NvStatus(0x2f));
            }
            Ok(mctp_size.div_ceil(MSG_PAGE_BYTES) as u32)
        },
        |frame| {
            unpack_message_620(frame, false)
                .map(|(nvdm_type, rpc, payload)| (nvdm_type, rpc, payload.len()))
        },
    )
}

/// The command-queue side of [`send_rpc`] and [`send_rpc_620`], which differ only in the message format: `pack(scratch,
/// seq, rpc, payload)` writes the whole message and returns its length and page count.
#[allow(clippy::too_many_arguments)]
fn send_packed<E>(
    io: &mut impl RegisterIo,
    indices: &mut RingIndices,
    queue_id: u32,
    cmdq_ring: &mut [u8],
    scratch: &mut [u8],
    function: u32,
    payload: &[u8],
    gfid: u32,
    pack: impl FnOnce(&mut [u8], u32, &RpcHeader, &[u8]) -> Result<(usize, u32), E>,
) -> Result<u32, NvStatus> {
    let head_reg = cmdq_head_reg(queue_id).ok_or(NvStatus::INVALID_ARGUMENT)?;
    let tail_reg = NV_PGSP_CMDQ_TAIL_0 + queue_id * 8;
    let cmdq_tail = io.read32(tail_reg)?;
    if cmdq_tail == u32::MAX {
        return Err(NvStatus(0x0f)); // NV_ERR_GPU_IS_LOST
    }
    let seq = indices.next_seq;
    let rpc = RpcHeader::request(function, payload.len() as u32, seq, gfid);
    let (total_len, elem_count) =
        pack(scratch, seq, &rpc, payload).map_err(|_| NvStatus::INVALID_ARGUMENT)?;
    if indices.tx_free_pages(cmdq_tail) < elem_count {
        return Err(NvStatus(0x1a)); // NV_ERR_INSUFFICIENT_RESOURCES
    }
    let new_head = write_ring_pages(
        cmdq_ring,
        indices.ring_pages,
        indices.tx_head,
        &scratch[..total_len],
    )
    .map_err(|_| NvStatus::INVALID_ARGUMENT)?;
    // The device must see the new command pages before the producer index
    // publishes them. A host without a DMA backing keeps the no-op default.
    io.publish_cmdq(cmdq_ring)?;
    io.write32(head_reg, new_head)?;
    indices.tx_head = new_head;
    indices.next_seq = seq.wrapping_add(1);
    if let Some(next_phase) = indices.phase.advance(function) {
        indices.phase = next_phase;
    }
    Ok(seq)
}

/// The message-queue side of [`recv_rpc`] and [`recv_rpc_620`], which differ only in the message format:
/// `elem_count(first_page)` gives the message's page count (or its own error), `unpack(frame)` decodes the whole
/// message into its tag (sequence number or NVDM type), RPC header and payload length.
fn recv_framed<T, E>(
    io: &mut impl RegisterIo,
    indices: &mut RingIndices,
    queue_id: u32,
    msgq_ring: &mut [u8],
    scratch: &mut [u8],
    elem_count: impl FnOnce(&[u8]) -> Result<u32, NvStatus>,
    unpack: impl FnOnce(&[u8]) -> Result<(T, RpcHeader, usize), E>,
) -> Result<Option<(T, RpcHeader, usize)>, NvStatus> {
    let head_reg = msgq_head_reg(queue_id).ok_or(NvStatus::INVALID_ARGUMENT)?;
    let tail_reg = NV_PGSP_MSGQ_TAIL_0 + queue_id * 8;
    let msgq_head = io.read32(head_reg)?;
    if msgq_head == u32::MAX {
        return Err(NvStatus(0x0f)); // NV_ERR_GPU_IS_LOST
    }
    let pending = indices.rx_pending_pages(msgq_head);
    if pending == 0 {
        return Ok(None);
    }
    // The producer index is visible before the payload in this protocol. Pull
    // the device-written pages into the CPU ring before decoding them.
    io.refresh_msgq(msgq_ring)?;
    // Read the first page to find the message's page count.
    read_ring_pages(msgq_ring, indices.ring_pages, indices.rx_tail, 1, scratch)
        .map_err(|_| NvStatus::INVALID_ARGUMENT)?;
    let elem_count = elem_count(scratch)?;
    if elem_count == 0 || elem_count > pending {
        return Err(NvStatus(0x2f));
    }
    if elem_count > 1 {
        read_ring_pages(
            msgq_ring,
            indices.ring_pages,
            indices.rx_tail,
            elem_count,
            scratch,
        )
        .map_err(|_| NvStatus::INVALID_ARGUMENT)?;
    }
    let frame_bytes = (elem_count as usize) * MSG_PAGE_BYTES;
    let (tag, rpc, payload_len) = unpack(&scratch[..frame_bytes]).map_err(|_| NvStatus(0x2f))?;
    let new_tail = (indices.rx_tail + elem_count) % indices.ring_pages;
    io.write32(tail_reg, new_tail)?;
    indices.rx_tail = new_tail;
    if let Some(next_phase) = indices.phase.advance(rpc.function) {
        indices.phase = next_phase;
    }
    Ok(Some((tag, rpc, payload_len)))
}

/// 620.70.06 fragmented RPC send using `CONTINUATION_RECORD` (`0x47`) over MCTP+NVDM.
#[allow(clippy::too_many_arguments)]
pub fn send_rpc_fragmented_620(
    io: &mut impl RegisterIo,
    indices: &mut RingIndices,
    queue_id: u32,
    cmdq_ring: &mut [u8],
    scratch: &mut [u8],
    function: u32,
    payload: &[u8],
    gfid: u32,
    max_rpc_bytes: usize,
) -> Result<(u32, u32), NvStatus> {
    send_fragments(
        send_rpc_620,
        io,
        indices,
        queue_id,
        cmdq_ring,
        scratch,
        function,
        payload,
        gfid,
        max_rpc_bytes,
    )
}

/// Sends an arbitrarily large RPC payload by automatically fragmenting across a primary packet
/// and zero or more `CONTINUATION_RECORD` (`0x47`) packets, matching `_nv013893rm` `[A]`.
///
/// Returns `(first_sequence, packets_sent)`.
#[allow(clippy::too_many_arguments)]
pub fn send_rpc_fragmented(
    io: &mut impl RegisterIo,
    indices: &mut RingIndices,
    queue_id: u32,
    cmdq_ring: &mut [u8],
    scratch: &mut [u8],
    function: u32,
    payload: &[u8],
    gfid: u32,
    max_rpc_bytes: usize,
) -> Result<(u32, u32), NvStatus> {
    send_fragments(
        send_rpc,
        io,
        indices,
        queue_id,
        cmdq_ring,
        scratch,
        function,
        payload,
        gfid,
        max_rpc_bytes,
    )
}

/// The fragment loop of [`send_rpc_fragmented`] and [`send_rpc_fragmented_620`]: the primary packet and the
/// `CONTINUATION_RECORD` (`0x47`) packets of `payload`, each sent with `send` (the release's single-RPC send).
#[allow(clippy::too_many_arguments)]
fn send_fragments<I: RegisterIo>(
    send: impl Fn(
        &mut I,
        &mut RingIndices,
        u32,
        &mut [u8],
        &mut [u8],
        u32,
        &[u8],
        u32,
    ) -> Result<u32, NvStatus>,
    io: &mut I,
    indices: &mut RingIndices,
    queue_id: u32,
    cmdq_ring: &mut [u8],
    scratch: &mut [u8],
    function: u32,
    payload: &[u8],
    gfid: u32,
    max_rpc_bytes: usize,
) -> Result<(u32, u32), NvStatus> {
    let start_seq = indices.next_seq;
    let mut splitter = ContinuationSplitter::new(function, payload, start_seq, gfid, max_rpc_bytes)
        .map_err(|_| NvStatus::INVALID_ARGUMENT)?;
    let mut packets = 0u32;
    while let Some((hdr, chunk)) = splitter.next_chunk() {
        let _ = send(
            io,
            indices,
            queue_id,
            cmdq_ring,
            scratch,
            hdr.function,
            chunk,
            gfid,
        )?;
        packets += 1;
    }
    Ok((start_seq, packets))
}

/// Receives and reassembles a primary RPC response followed by zero or more
/// `CONTINUATION_RECORD` (`0x47`) packets into `out_payload`, matching `_nv013893rm` `[A]`.
#[allow(clippy::too_many_arguments)]
pub fn recv_rpc_reassembled(
    io: &mut impl RegisterIo,
    indices: &mut RingIndices,
    queue_id: u32,
    msgq_ring: &mut [u8],
    scratch: &mut [u8],
    expected_func: u32,
    start_seq: u32,
    out_payload: &mut [u8],
) -> Result<(NvStatus, usize), NvStatus> {
    let mut asm = ContinuationAssembler::new(expected_func, start_seq, out_payload.len());
    while !asm.is_complete() {
        let Some((_, rpc, plen)) = recv_rpc(io, indices, queue_id, msgq_ring, scratch)? else {
            return Err(NvStatus(0x65)); // NV_ERR_TIMEOUT
        };
        let pstart = MSG_ELEM_HEADER_BYTES + RPC_HEADER_BYTES;
        asm.push(&rpc, &scratch[pstart..pstart + plen], out_payload)
            .map_err(|_| NvStatus(0x25))?;
    }
    Ok((asm.primary_status(), asm.received_bytes()))
}

/// Result of [`wait_for_rm_init_done`] (`_nv041450rm`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct InitDoneSummary {
    pub sequencer_cmds_executed: u32,
    pub nocat_records_seen: u32,
    pub last_nocat: Option<GspPostNocatRecord>,
}

/// Polls the GSP status queue for `GSP_INIT_DONE` (`0x1001`) matching `_nv041450rm`
/// (`kgspWaitForRmInitDone` `[A]`), dispatching any intervening `GSP_RUN_CPU_SEQUENCER` (`0x1002`)
/// and decoding any `GSP_POST_NOCAT_RECORD` (`0x1020`) events.
#[inline(never)]
pub fn wait_for_rm_init_done<H: SequencerHost>(
    host: &mut H,
    indices: &mut RingIndices,
    queue_id: u32,
    msgq_ring: &mut [u8],
    scratch: &mut [u8],
    max_polls: u32,
) -> Result<InitDoneSummary, NvStatus> {
    wait_for_rm_init_done_with_abi(
        host,
        indices,
        queue_id,
        msgq_ring,
        scratch,
        max_polls,
        GspAbiVersion::R580,
    )
}

/// ABI-aware variant of [`wait_for_rm_init_done`]: selects R620 MCTP/NVDM or R580 legacy
/// receive framing according to `abi`.
#[inline(never)]
pub fn wait_for_rm_init_done_with_abi<H: SequencerHost>(
    host: &mut H,
    indices: &mut RingIndices,
    queue_id: u32,
    msgq_ring: &mut [u8],
    scratch: &mut [u8],
    max_polls: u32,
    abi: GspAbiVersion,
) -> Result<InitDoneSummary, NvStatus> {
    let mut sequencer_cmds_executed = 0u32;
    let mut nocat_records_seen = 0u32;
    let mut last_nocat = None;
    let polls = max_polls.max(1);
    let pstart = match abi {
        GspAbiVersion::R620 => MSG_ELEM_HDR_620_NO_ENC + RPC_HEADER_BYTES,
        GspAbiVersion::R580 => MSG_ELEM_HEADER_BYTES + RPC_HEADER_BYTES,
    };
    for _ in 0..polls {
        let received = match abi {
            GspAbiVersion::R620 => recv_rpc_620(host, indices, queue_id, msgq_ring, scratch)?
                .map(|(_, rpc, plen)| (rpc, plen)),
            GspAbiVersion::R580 => recv_rpc(host, indices, queue_id, msgq_ring, scratch)?
                .map(|(_, rpc, plen)| (rpc, plen)),
        };
        match received {
            Some((rpc, plen)) => {
                if rpc.function == event::GSP_RUN_CPU_SEQUENCER {
                    let ran =
                        dispatch_sequencer_event(host, &rpc, &scratch[pstart..pstart + plen])?;
                    sequencer_cmds_executed = sequencer_cmds_executed.saturating_add(ran);
                } else if rpc.function == event::GSP_POST_NOCAT_RECORD {
                    if let Ok(rec) = GspPostNocatRecord::decode(&scratch[pstart..pstart + plen]) {
                        last_nocat = Some(rec);
                    }
                    nocat_records_seen = nocat_records_seen.saturating_add(1);
                } else if rpc.function == event::GSP_INIT_DONE {
                    if rpc.rpc_result != 0 {
                        return Err(NvStatus(rpc.rpc_result));
                    }
                    return Ok(InitDoneSummary {
                        sequencer_cmds_executed,
                        nocat_records_seen,
                        last_nocat,
                    });
                }
            }
            None => host.delay_us(10),
        }
    }
    Err(NvStatus(0x65)) // NV_ERR_TIMEOUT
}

/// Dispatches an inbound `GSP_RUN_CPU_SEQUENCER` (`0x1002`) payload (`0x28`-byte
/// `rpc_run_cpu_sequencer_v17_00` header followed by packed `gsp_sequencer` command stream,
/// matching `_nv041260rm`) against `host`.
pub fn dispatch_sequencer_event(
    host: &mut impl SequencerHost,
    rpc: &RpcHeader,
    payload: &[u8],
) -> Result<u32, NvStatus> {
    if rpc.function != event::GSP_RUN_CPU_SEQUENCER {
        return Err(NvStatus::INVALID_ARGUMENT);
    }
    execute_rpc_sequencer(host, payload)
}

/// Configuration for [`prepare_gsp_boot`] / [`execute_gsp_boot`] / [`boot_gsp_rm`].
#[derive(Clone, Copy, Debug)]
pub struct GspBootConfig {
    pub boot_id: BootId,
    pub fb_size: u64,
    pub wpr_meta_dma: u64,
    pub radix3_elf_dma: u64,
    pub bootloader_dma: u64,
    pub bootloader_size: u64,
    pub signature_dma: u64,
    pub crash_report_dma: u64,
    pub crash_report_size: u32,
    pub ring_pages: u32,
    pub max_poll_iters: u32,
    pub confidential_compute: bool,
}

/// Signature sysmem alignment: `_kgspCreateSignatureMemdesc` aligns the buffer to 256 bytes
/// "because that's the alignment needed for Booter DMA".
pub const GSP_SIGNATURE_DMA_ALIGN: u64 = 256;
/// CrashCat sysmem queue size handed to GSP-RM as `sizeOfCrashReportQueue`
/// (`kgspGetCrashcatSysmemBufferSize`, 4096 bytes on CrashCat-capable chips).
pub const GSP_CRASH_REPORT_BYTES: u64 = 0x1000;

/// Sizes of the sysmem payloads that GSP boot needs in buffers of their own.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GspBootPayloadSizes {
    /// `.fwimage` length (also `sizeOfRadix3Elf` in the WPR metadata).
    pub fwimage_bytes: u64,
    /// Page tables plus firmware data pages: the `kgspCreateRadix3` allocation.
    pub radix3_total_bytes: u64,
    /// `.fwsignature_<chip>` length (`sizeOfSignature`).
    pub signature_bytes: u64,
    /// Signature buffer size (`NV_ALIGN_UP(signatureSize, 256)`).
    pub signature_alloc_bytes: u64,
}

/// Parses the GSP container and returns the exact sizes of the radix3, signature and
/// crash-report payloads, so the caller can allocate them before building
/// [`GspBootConfig`]. Mirrors `_kgspFwContainerGetSection` + `kgspCreateRadix3` sizing.
pub fn boot_payload_sizes(
    fw_bytes: &[u8],
    boot_id: BootId,
    confidential_compute: bool,
    abi: GspAbiVersion,
) -> Result<GspBootPayloadSizes, NvStatus> {
    let profile = boot_id.profile().ok_or(NvStatus::NOT_SUPPORTED)?;
    let fw = GspFirmware::parse(fw_bytes).map_err(|_| NvStatus(0x25))?;
    // Any release the session's ABI is defined for: R580 has one, R620 has two patch
    // releases (620.70.06 and 620.73.04), and workstations ship only one of them.
    if !fw.validate_version_any(accepted_fw_versions(abi)) {
        return Err(NvStatus(0x25));
    }
    let fwimage = fw.fwimage().ok_or(NvStatus(0x25))?;
    let signature = fw
        .signature_for(&profile, confidential_compute)
        .ok_or(NvStatus(0x25))?;
    let radix3 = GspRadix3Layout::compute(fwimage.len() as u64).ok_or(NvStatus(0x5b))?;
    Ok(GspBootPayloadSizes {
        fwimage_bytes: fwimage.len() as u64,
        radix3_total_bytes: radix3.total_bytes(),
        signature_bytes: signature.len() as u64,
        signature_alloc_bytes: align_up(signature.len() as u64, GSP_SIGNATURE_DMA_ALIGN),
    })
}

/// Which boot payload buffer a [`GspPayloadSink::write`] call targets.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GspPayloadBuffer {
    /// Page tables only (`pt_bytes` at offset 0): levels 0-2 directories.
    Radix3,
    /// The firmware data pages the level-2 entries map, one linear buffer whatever their
    /// physical placement.
    Radix3Data,
    Signature,
    CrashReport,
    Bootloader,
}

/// Destination for the boot payload writes, so a caller can stream them into DMA
/// buffers without staging the whole image in memory. `offset` is relative to the
/// buffer's base device address.
pub trait GspPayloadSink {
    fn write(
        &mut self,
        buffer: GspPayloadBuffer,
        offset: u64,
        bytes: &[u8],
    ) -> Result<(), NvStatus>;
}

/// Writes the three boot payload buffers exactly as 580.178.04 does:
///
/// - radix3: page tables from [`GspRadix3Layout::pte_page_paged`] into [`GspPayloadBuffer::Radix3`],
///   then `.fwimage` into [`GspPayloadBuffer::Radix3Data`] (its last page is left zero, matching
///   `kgspCreateRadix3`). Level-2 entries carry the address of each data page from
///   `radix3_data_runs`, so the data never has to be contiguous;
/// - signature: the per-chip `.fwsignature_*` bytes, zero padded to 256 bytes
///   (`_kgspCreateSignatureMemdesc`);
/// - crash report: zeroed, 4096 bytes (`kgspGetCrashcatSysmemBufferSize`).
///
/// `scratch` must be at least 4096 bytes and is used one page at a time.
#[allow(clippy::too_many_arguments)]
pub fn write_boot_payloads(
    fw_bytes: &[u8],
    boot_id: BootId,
    confidential_compute: bool,
    abi: GspAbiVersion,
    radix3_pt_dma: u64,
    radix3_data_runs: &[PageRun],
    scratch: &mut [u8],
    sink: &mut impl GspPayloadSink,
    bootloader: Option<crate::gpu::gsp_ucode::GspBootUcode>,
) -> Result<GspBootPayloadSizes, NvStatus> {
    if scratch.len() < 0x1000 {
        return Err(NvStatus::INVALID_ARGUMENT);
    }
    let sizes = boot_payload_sizes(fw_bytes, boot_id, confidential_compute, abi)?;
    let profile = boot_id.profile().ok_or(NvStatus::NOT_SUPPORTED)?;
    let fw = GspFirmware::parse(fw_bytes).map_err(|_| NvStatus(0x25))?;
    let fwimage = fw.fwimage().ok_or(NvStatus(0x25))?;
    let signature_src = fw
        .signature_for(&profile, confidential_compute)
        .ok_or(NvStatus(0x25))?;
    let layout = GspRadix3Layout::compute(sizes.fwimage_bytes).ok_or(NvStatus(0x5b))?;
    if page_run_bytes(radix3_data_runs) < layout.num_pages.saturating_mul(0x1000) {
        return Err(NvStatus(0x5b));
    }

    for level in 0..3usize {
        for page in 0..layout.level_pages(level) {
            layout
                .pte_page_paged(
                    level,
                    page,
                    radix3_pt_dma,
                    radix3_data_runs,
                    &mut scratch[..0x1000],
                )
                .ok_or(NvStatus(0x5b))?;
            sink.write(
                GspPayloadBuffer::Radix3,
                layout.level_offset(level) + page * 0x1000,
                &scratch[..0x1000],
            )?;
        }
    }

    sink.write(GspPayloadBuffer::Radix3Data, 0, fwimage)?;
    let tail = sizes.radix3_total_bytes - layout.data_offset() - sizes.fwimage_bytes;
    zero_words(&mut scratch[..0x1000]);
    if tail != 0 {
        sink.write(
            GspPayloadBuffer::Radix3Data,
            sizes.fwimage_bytes,
            &scratch[..tail as usize],
        )?;
    }

    sink.write(GspPayloadBuffer::Signature, 0, signature_src)?;
    let pad = sizes.signature_alloc_bytes - sizes.signature_bytes;
    if pad != 0 {
        sink.write(
            GspPayloadBuffer::Signature,
            sizes.signature_bytes,
            &scratch[..pad as usize],
        )?;
    }

    sink.write(
        GspPayloadBuffer::CrashReport,
        0,
        &scratch[..GSP_CRASH_REPORT_BYTES as usize],
    )?;

    if let Some(u) = bootloader {
        sink.write(GspPayloadBuffer::Bootloader, 0, u.image)?;
    }

    Ok(sizes)
}

/// Zeroes a page with 64-bit stores; `fill` would lower to a `memset` call that the
/// kernel-module codegen gate rejects.
fn zero_words(buf: &mut [u8]) {
    // `black_box` stops the compiler folding this loop into a `memset` call, which the
    // kernel-module codegen gate rejects.
    let (words, _) = buf.as_chunks_mut::<8>();
    for word in words {
        *word = core::hint::black_box(0u64).to_le_bytes();
    }
}

const fn align_up(value: u64, align: u64) -> u64 {
    let mask = align - 1;
    (value + mask) & !mask
}

/// Validated pre-boot plan produced by [`prepare_gsp_boot`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GspBootPlan {
    pub profile: ChipProfile,
    pub fw_family: GspFirmwareChipFamily,
    pub radix3: GspRadix3Layout,
    pub fwimage_bytes: u64,
    pub signature_bytes: u64,
}

/// Result of a completed [`boot_gsp_rm`] handshake.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GspBootOutcome {
    pub plan: GspBootPlan,
    pub indices: RingIndices,
    pub sequencer_cmds_executed: u32,
    pub init_done_received: bool,
}

/// Validates the GSP-RM ELF64 image (`.fwversion == "580.178.04"`, `.fwimage`, per-chip
/// `.fwsignature_*`), computes [`GspRadix3Layout`], and writes the architecture-exact 256-byte
/// [`GspFwWprMeta`] into `wpr_meta_out`.
#[inline(never)]
pub fn prepare_gsp_boot(
    fw_bytes: &[u8],
    cfg: &GspBootConfig,
    wpr_meta_out: &mut GspFwWprMeta,
    abi: GspAbiVersion,
) -> Result<GspBootPlan, NvStatus> {
    let profile = cfg.boot_id.profile().ok_or(NvStatus::NOT_SUPPORTED)?;
    if !profile.family.uses_gsp_rm() || !profile.gsp_supported {
        return Err(NvStatus::NOT_SUPPORTED);
    }
    let fw_family = GspFirmwareChipFamily::from_boot_id(&cfg.boot_id);
    if fw_family == GspFirmwareChipFamily::Null {
        return Err(NvStatus::NOT_SUPPORTED);
    }
    let bootloader = crate::gpu::gsp_ucode::bootloader_for(fw_family);
    let fw = GspFirmware::parse(fw_bytes).map_err(|_| NvStatus(0x25))?;
    if !fw.validate_version_any(accepted_fw_versions(abi)) {
        return Err(NvStatus(0x25)); // NV_ERR_INVALID_DATA
    }
    let fwimage = fw.fwimage().ok_or(NvStatus(0x25))?;
    let signature = fw
        .signature_for(&profile, cfg.confidential_compute)
        .ok_or(NvStatus(0x25))?;
    let fwimage_bytes = fwimage.len() as u64;
    let signature_bytes = signature.len() as u64;
    let radix3 = GspRadix3Layout::compute(fwimage_bytes).ok_or(NvStatus(0x5b))?;
    let params = crate::gpu::gsp_boot::wpr_params_for_profile(&profile, false);
    let gsp_fw_heap_size = calculate_wpr_heap_size(
        cfg.fb_size,
        0,
        params.heap_min_mb,
        params.heap_max_mb,
        u32::MAX,
        params.heap_extra_bytes,
        0,
    );

    *wpr_meta_out = match profile.family {
        ArchFamily::Turing | ArchFamily::Ampere | ArchFamily::Ada => {
            let inp = Tu102WprInputs {
                fb_size: cfg.fb_size,
                vga_workspace_offset: None,
                fb_cap_offset: None,
                top_reserved_size: 0,
                frts_size: params.frts_size,
                sysmem_addr_of_radix3_elf: cfg.radix3_elf_dma,
                size_of_radix3_elf: fwimage_bytes,
                sysmem_addr_of_bootloader: cfg.bootloader_dma,
                size_of_bootloader: cfg.bootloader_size,
                bootloader_code_offset: bootloader.map_or(0, |u| u64::from(u.code_offset)),
                bootloader_data_offset: bootloader.map_or(0, |u| u64::from(u.data_offset)),
                bootloader_manifest_offset: bootloader.map_or(0, |u| u64::from(u.manifest_offset)),
                sysmem_addr_of_signature: cfg.signature_dma,
                size_of_signature: signature_bytes,
                non_wpr_heap_size: params.non_wpr_heap_size,
                gsp_fw_heap_size,
                sysmem_addr_of_crash_report: cfg.crash_report_dma,
                size_of_crash_report: cfg.crash_report_size,
                vf_partition_count: 0,
                boost_clocks: false,
            };
            init_wpr_meta_tu102(&inp).ok_or(NvStatus(0x25))?
        }
        ArchFamily::Hopper
        | ArchFamily::Blackwell1
        | ArchFamily::Blackwell2
        | ArchFamily::Rubin => {
            let inp = Gh100WprInputs {
                pmu_reserved_size: params.pmu_reserved_size as u32,
                sysmem_addr_of_radix3_elf: cfg.radix3_elf_dma,
                size_of_radix3_elf: fwimage_bytes,
                sysmem_addr_of_bootloader: cfg.bootloader_dma,
                size_of_bootloader: cfg.bootloader_size,
                bootloader_code_offset: bootloader.map_or(0, |u| u64::from(u.code_offset)),
                bootloader_data_offset: bootloader.map_or(0, |u| u64::from(u.data_offset)),
                bootloader_manifest_offset: bootloader.map_or(0, |u| u64::from(u.manifest_offset)),
                sysmem_addr_of_signature: cfg.signature_dma,
                size_of_signature: signature_bytes,
                non_wpr_heap_size: params.non_wpr_heap_size,
                gsp_fw_heap_size,
                frts_size: params.frts_size,
                vf_partition_count: 0,
                sysmem_addr_of_crash_report: cfg.crash_report_dma,
                size_of_crash_report: cfg.crash_report_size,
                sriov_enabled: false,
            };
            if matches!(
                profile.family,
                ArchFamily::Blackwell1 | ArchFamily::Blackwell2 | ArchFamily::Rubin
            ) && profile.boot42_impl == 0xb
            {
                init_wpr_meta_gb10b(&inp)
            } else {
                init_wpr_meta_gh100(&inp)
            }
        }
        ArchFamily::Kepler
        | ArchFamily::Maxwell1
        | ArchFamily::Maxwell2
        | ArchFamily::Pascal
        | ArchFamily::Volta => {
            return Err(NvStatus::NOT_SUPPORTED);
        }
    };

    Ok(GspBootPlan {
        profile,
        fw_family,
        radix3,
        fwimage_bytes,
        signature_bytes,
    })
}

/// Executes the GSP-RM BAR0 boot handoff (`NV_PGSP_QUEUE_HEAD/TAIL`, `NV_PGSP_FALCON_MAILBOX0/1`),
/// sends initial boot RPCs (`GSP_SET_SYSTEM_INFO`, `SET_REGISTRY`), drives the
/// `GSP_RUN_CPU_SEQUENCER` (`0x1002`) + `GSP_INIT_DONE` (`0x1001`) handshake loop, and completes
/// `GET_GSP_STATIC_INFO` + `GSP_INIT_POST_OBJGPU` into `BootPhase::Ready`.
#[inline(never)]
pub fn execute_gsp_boot<H: SequencerHost>(
    host: &mut H,
    plan: GspBootPlan,
    cfg: &GspBootConfig,
    cmdq_ring: &mut [u8],
    msgq_ring: &mut [u8],
    scratch: &mut [u8],
) -> Result<GspBootOutcome, NvStatus> {
    execute_gsp_boot_with_abi(
        host,
        plan,
        cfg,
        cmdq_ring,
        msgq_ring,
        scratch,
        GspAbiVersion::R580,
    )
}

/// ABI-aware variant of [`execute_gsp_boot`]: frames all boot RPCs and `wait_for_rm_init_done`
/// with either R620 MCTP/NVDM or R580 legacy framing according to `abi`.
#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub fn execute_gsp_boot_with_abi<H: SequencerHost>(
    host: &mut H,
    plan: GspBootPlan,
    cfg: &GspBootConfig,
    cmdq_ring: &mut [u8],
    msgq_ring: &mut [u8],
    scratch: &mut [u8],
    abi: GspAbiVersion,
) -> Result<GspBootOutcome, NvStatus> {
    if cfg.ring_pages < 2 || scratch.len() < MSG_PAGE_BYTES {
        return Err(NvStatus::INVALID_ARGUMENT);
    }
    let mut indices = RingIndices::new(cfg.ring_pages);

    // 1. Reset CPU-owned queue pointers and execute architecture-exact RISC-V early bootstrap
    //    (TU10x/GA100 & GA10x/AD10x: MAILBOX0/1 + FALCON_OS; GH100/GB10x/GB20x: MAILBOX0/1 + BCR + CPUCTL).
    host.write32(NV_PGSP_QUEUE_HEAD_0, 0)?;
    host.write32(NV_PGSP_MSGQ_TAIL_0, 0)?;
    let boot_class =
        GspBootstrapClass::from_fw_family(plan.fw_family).ok_or(NvStatus::NOT_SUPPORTED)?;
    let bootloader = crate::gpu::gsp_ucode::bootloader_for(plan.fw_family);
    let boot_args = GspRiscvBootstrapArgs {
        class: boot_class,
        wpr_meta_dma: cfg.wpr_meta_dma,
        libos_args_dma: cfg.wpr_meta_dma,
        bootloader_dma: cfg.bootloader_dma,
        bootloader_code_offset: bootloader.map_or(0, |u| u.code_offset),
        bootloader_data_offset: bootloader.map_or(0, |u| u.data_offset),
        bootloader_manifest_offset: bootloader.map_or(0, |u| u.manifest_offset),
        os_version: 0,
        cc_scratch_val: 0,
    };
    bootstrap_riscv_os_early(host, &boot_args)?;

    let send_boot_rpc = |host: &mut H,
                         indices: &mut RingIndices,
                         cmdq_ring: &mut [u8],
                         scratch: &mut [u8],
                         function: u32,
                         payload: &[u8]|
     -> Result<u32, NvStatus> {
        match abi {
            GspAbiVersion::R620 => send_rpc_620(
                host,
                indices,
                PRIMARY_QUEUE_ID,
                cmdq_ring,
                scratch,
                function,
                payload,
                0,
            ),
            GspAbiVersion::R580 => send_rpc(
                host,
                indices,
                PRIMARY_QUEUE_ID,
                cmdq_ring,
                scratch,
                function,
                payload,
                0,
            ),
        }
    };

    // 2. Enqueue initial boot RPCs before GSP-RM completes early init:
    //    populate real `GspSystemInfo` (gpuPhysAddr, fbSize, chipId, bus/dev) instead of zeros.
    let mut sys_info = [0u8; 64];
    sys_info[0..8].copy_from_slice(&cfg.fb_size.to_le_bytes());
    sys_info[8..12].copy_from_slice(&cfg.boot_id.chip_id.to_le_bytes());
    sys_info[12..16].copy_from_slice(&cfg.boot_id.architecture.to_le_bytes());
    sys_info[16..20].copy_from_slice(&cfg.boot_id.implementation.to_le_bytes());
    sys_info[20..24].copy_from_slice(&u32::from(cfg.confidential_compute).to_le_bytes());
    sys_info[24..32].copy_from_slice(&cfg.wpr_meta_dma.to_le_bytes());
    sys_info[32..40].copy_from_slice(&cfg.radix3_elf_dma.to_le_bytes());
    send_boot_rpc(
        host,
        &mut indices,
        cmdq_ring,
        scratch,
        func::GSP_SET_SYSTEM_INFO,
        &sys_info,
    )?;
    let reg_payload = [0u8; 8];
    send_boot_rpc(
        host,
        &mut indices,
        cmdq_ring,
        scratch,
        func::SET_REGISTRY,
        &reg_payload,
    )?;

    // 3. Poll status queue via `wait_for_rm_init_done_with_abi` (`_nv041450rm`) for
    //    `GSP_RUN_CPU_SEQUENCER` (`0x1002`), `GSP_POST_NOCAT_RECORD` (`0x1020`), and `GSP_INIT_DONE` (`0x1001`).
    let summary = wait_for_rm_init_done_with_abi(
        host,
        &mut indices,
        PRIMARY_QUEUE_ID,
        msgq_ring,
        scratch,
        cfg.max_poll_iters,
        abi,
    )?;
    let sequencer_cmds_executed = summary.sequencer_cmds_executed;
    let init_done_received = true;
    if indices.phase != BootPhase::InitDoneReceived {
        return Err(NvStatus(0x65)); // NV_ERR_TIMEOUT
    }

    // 4. Complete post-init RPC handshake to reach BootPhase::Ready.
    send_boot_rpc(
        host,
        &mut indices,
        cmdq_ring,
        scratch,
        func::GET_GSP_STATIC_INFO,
        &[],
    )?;
    send_boot_rpc(
        host,
        &mut indices,
        cmdq_ring,
        scratch,
        func::GSP_INIT_POST_OBJGPU,
        &[],
    )?;
    if indices.phase != BootPhase::Ready {
        return Err(NvStatus(0x40)); // NV_ERR_INVALID_STATE
    }

    Ok(GspBootOutcome {
        plan,
        indices,
        sequencer_cmds_executed,
        init_done_received,
    })
}

/// GSP RPC `CONTINUATION_RECORD` function ID (`NV_VGPU_MSG_FUNCTION_CONTINUATION_RECORD = 0x47`,
/// REA `_nv013893rm`). Multi-element RPC replies larger than a single queue element are split
/// into an initial record followed by one or more `CONTINUATION_RECORD` chunks.
pub const GSP_FUNC_CONTINUATION_RECORD: u32 = 0x47;

/// Zero-allocation reassembler for fragmented GSP-RM RPC responses (`_nv013893rm`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GspContinuationAssembler {
    pub expected_len: usize,
    pub written: usize,
    pub chunks: u32,
}

impl GspContinuationAssembler {
    pub const fn new(expected_len: usize) -> Self {
        Self {
            expected_len,
            written: 0,
            chunks: 0,
        }
    }

    /// Appends either the initial RPC payload or a `CONTINUATION_RECORD` (`0x47`) chunk into `out`.
    pub fn push_chunk(&mut self, chunk: &[u8], out: &mut [u8]) -> Result<bool, NvStatus> {
        let remaining = self.expected_len.saturating_sub(self.written);
        let take = chunk.len().min(remaining);
        if self.written + take > out.len() {
            return Err(NvStatus(0x02)); // NV_ERR_BUFFER_TOO_SMALL
        }
        out[self.written..self.written + take].copy_from_slice(&chunk[..take]);
        self.written += take;
        self.chunks += 1;
        Ok(self.written >= self.expected_len)
    }

    pub const fn is_complete(&self) -> bool {
        self.written >= self.expected_len
    }
}

/// Full end-to-end GSP-RM boot pipeline: validates ELF + ABI-scoped `.fwversion`, builds
/// `GspRadix3Layout` and architecture-exact `GspFwWprMeta`, writes BAR0 boot handoff registers,
/// runs the `GSP_RUN_CPU_SEQUENCER` + `GSP_INIT_DONE` RPC loop, and advances to `BootPhase::Ready`.
#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub fn boot_gsp_rm<H: SequencerHost>(
    host: &mut H,
    fw_bytes: &[u8],
    cfg: &GspBootConfig,
    wpr_meta_out: &mut GspFwWprMeta,
    cmdq_ring: &mut [u8],
    msgq_ring: &mut [u8],
    scratch: &mut [u8],
    abi: GspAbiVersion,
) -> Result<GspBootOutcome, NvStatus> {
    let plan = prepare_gsp_boot(fw_bytes, cfg, wpr_meta_out, abi)?;
    execute_gsp_boot_with_abi(host, plan, cfg, cmdq_ring, msgq_ring, scratch, abi)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu::gsp_rpc::{
        func, RmControlHeader, MSG_ELEM_HEADER_BYTES, RM_CONTROL_HEADER_BYTES, RPC_HEADER_BYTES,
    };
    use crate::gpu::gsp_sequencer::opcode;
    extern crate std;
    use std::{collections::BTreeMap, vec};

    struct MockGspBar0 {
        regs: BTreeMap<u32, u32>,
        delays: u32,
    }

    impl MockGspBar0 {
        fn new() -> Self {
            Self {
                regs: BTreeMap::new(),
                delays: 0,
            }
        }
    }

    impl RegisterIo for MockGspBar0 {
        fn read32(&mut self, offset: u32) -> Result<u32, NvStatus> {
            Ok(*self.regs.get(&offset).unwrap_or(&0))
        }
        fn write32(&mut self, offset: u32, value: u32) -> Result<(), NvStatus> {
            self.regs.insert(offset, value);
            Ok(())
        }
    }

    impl SequencerHost for MockGspBar0 {
        fn delay_us(&mut self, us: u32) {
            self.delays += us;
        }
        fn store_reg(&mut self, _index: u32, _value: u32) -> Result<(), NvStatus> {
            Ok(())
        }
        fn core_op(&mut self, _op: u32) -> Result<(), NvStatus> {
            Ok(())
        }
    }

    /// A host whose CPU queues and DMA queues are deliberately separate, so a
    /// queue update is only observable to the device through the publish hook
    /// and a device reply is only observable to the CPU through the refresh
    /// hook.
    struct SplitQueueHost {
        regs: BTreeMap<u32, u32>,
        cmdq_dma: std::vec::Vec<u8>,
        msgq_dma: std::vec::Vec<u8>,
        publishes: u32,
        refreshes: u32,
        head_writes: u32,
        published_head_writes: u32,
    }

    impl SplitQueueHost {
        fn new(ring_pages: u32) -> Self {
            Self {
                regs: BTreeMap::new(),
                cmdq_dma: vec![0u8; (ring_pages as usize) * MSG_PAGE_BYTES],
                msgq_dma: vec![0u8; (ring_pages as usize) * MSG_PAGE_BYTES],
                publishes: 0,
                refreshes: 0,
                head_writes: 0,
                published_head_writes: 0,
            }
        }
    }

    impl RegisterIo for SplitQueueHost {
        fn read32(&mut self, offset: u32) -> Result<u32, NvStatus> {
            Ok(*self.regs.get(&offset).unwrap_or(&0))
        }
        fn write32(&mut self, offset: u32, value: u32) -> Result<(), NvStatus> {
            if offset == NV_PGSP_QUEUE_HEAD_0 {
                self.head_writes += 1;
                if self.publishes > 0 {
                    self.published_head_writes += 1;
                }
            }
            self.regs.insert(offset, value);
            Ok(())
        }
        fn publish_cmdq(&mut self, ring: &[u8]) -> Result<(), NvStatus> {
            self.cmdq_dma.copy_from_slice(ring);
            self.publishes += 1;
            Ok(())
        }
        fn refresh_msgq(&mut self, ring: &mut [u8]) -> Result<(), NvStatus> {
            ring.copy_from_slice(&self.msgq_dma);
            self.refreshes += 1;
            Ok(())
        }
    }

    impl SequencerHost for SplitQueueHost {
        fn delay_us(&mut self, _us: u32) {}
        fn store_reg(&mut self, _index: u32, _value: u32) -> Result<(), NvStatus> {
            Ok(())
        }
        fn core_op(&mut self, _op: u32) -> Result<(), NvStatus> {
            Ok(())
        }
    }

    #[test]
    fn send_publishes_cmdq_to_dma_before_doorbell() {
        const RING_PAGES: u32 = 4;
        let mut host = SplitQueueHost::new(RING_PAGES);
        let mut indices = RingIndices::new(RING_PAGES);
        let mut cmdq = vec![0u8; (RING_PAGES as usize) * MSG_PAGE_BYTES];
        let mut scratch = vec![0u8; 2 * MSG_PAGE_BYTES];

        send_rpc(
            &mut host,
            &mut indices,
            PRIMARY_QUEUE_ID,
            &mut cmdq,
            &mut scratch,
            func::GSP_SET_SYSTEM_INFO,
            &[0u8; 16],
            0,
        )
        .unwrap();

        assert_eq!(host.publishes, 1);
        assert_eq!(host.head_writes, 1);
        assert_eq!(host.published_head_writes, 1);
        assert_eq!(host.cmdq_dma, cmdq);
        assert_ne!(host.cmdq_dma, vec![0u8; host.cmdq_dma.len()]);
    }

    #[test]
    fn send_rpc_620_publishes_cmdq_to_dma_before_doorbell() {
        const RING_PAGES: u32 = 4;
        let mut host = SplitQueueHost::new(RING_PAGES);
        let mut indices = RingIndices::new(RING_PAGES);
        let mut cmdq = vec![0u8; (RING_PAGES as usize) * MSG_PAGE_BYTES];
        let mut scratch = vec![0u8; 2 * MSG_PAGE_BYTES];

        send_rpc_620(
            &mut host,
            &mut indices,
            PRIMARY_QUEUE_ID,
            &mut cmdq,
            &mut scratch,
            func::GSP_SET_SYSTEM_INFO,
            &[0u8; 16],
            0,
        )
        .unwrap();

        assert_eq!(host.publishes, 1);
        assert_eq!(host.head_writes, 1);
        assert_eq!(host.published_head_writes, 1);
        assert_eq!(host.cmdq_dma, cmdq);
    }

    #[test]
    fn recv_refreshes_msgq_from_dma_before_decode() {
        const RING_PAGES: u32 = 4;
        let mut host = SplitQueueHost::new(RING_PAGES);
        let mut indices = RingIndices::new(RING_PAGES);
        let mut scratch = vec![0u8; 2 * MSG_PAGE_BYTES];
        let mut cpu_msgq = vec![0u8; (RING_PAGES as usize) * MSG_PAGE_BYTES];

        let mut frame = vec![0u8; MSG_PAGE_BYTES];
        let rpc = RpcHeader::request(event::GSP_INIT_DONE, 0, 7, 0);
        let (len, _) = pack_message(&mut frame, 7, &rpc, &[]).unwrap();
        let head = write_ring_pages(&mut host.msgq_dma, RING_PAGES, 0, &frame[..len]).unwrap();
        host.regs.insert(msgq_head_reg(0).unwrap(), head);

        let (seq, decoded, _) = recv_rpc(&mut host, &mut indices, 0, &mut cpu_msgq, &mut scratch)
            .unwrap()
            .unwrap();

        assert_eq!(seq, 7);
        assert_eq!(decoded.function, event::GSP_INIT_DONE);
        assert_eq!(host.refreshes, 1);
        assert_eq!(cpu_msgq, host.msgq_dma);
    }

    #[test]
    fn full_gsp_boot_uses_split_cpu_and_dma_queues() {
        const RING_PAGES: u32 = 8;
        let boot_id = BootId::from_pmc_boot(0x1620_00a1, 0x1620_0000);
        let elf = build_sim_gsp_elf(b"580.178.04\0", ".fwsignature_tu10x", 0x1_0000);
        let mut host = SplitQueueHost::new(RING_PAGES);
        let mut cmdq = vec![0u8; (RING_PAGES as usize) * MSG_PAGE_BYTES];
        let mut msgq = vec![0u8; (RING_PAGES as usize) * MSG_PAGE_BYTES];
        let mut scratch = vec![0u8; 2 * MSG_PAGE_BYTES];
        let mut wpr_meta = GspFwWprMeta::zeroed();

        let mut seq_payload = vec![0u8; 0x28 + 12];
        seq_payload[0..4].copy_from_slice(&4u32.to_le_bytes());
        seq_payload[4..8].copy_from_slice(&3u32.to_le_bytes());
        seq_payload[0x28..0x2c].copy_from_slice(&opcode::REG_WRITE.to_le_bytes());
        seq_payload[0x2c..0x30].copy_from_slice(&0x0011_0040u32.to_le_bytes());
        seq_payload[0x30..0x34].copy_from_slice(&0xCAFE_BABEu32.to_le_bytes());
        let mut gsp_head = 0u32;
        let mut frame = vec![0u8; MSG_PAGE_BYTES];
        let mut rpc =
            RpcHeader::request(event::GSP_RUN_CPU_SEQUENCER, seq_payload.len() as u32, 0, 0);
        rpc.rpc_result = 0;
        rpc.rpc_result_private = 0;
        let (len, _) = pack_message(&mut frame, 0, &rpc, &seq_payload).unwrap();
        gsp_head =
            write_ring_pages(&mut host.msgq_dma, RING_PAGES, gsp_head, &frame[..len]).unwrap();
        let mut rpc = RpcHeader::request(event::GSP_INIT_DONE, 0, 1, 0);
        rpc.rpc_result = 0;
        rpc.rpc_result_private = 0;
        let (len, _) = pack_message(&mut frame, 1, &rpc, &[]).unwrap();
        gsp_head =
            write_ring_pages(&mut host.msgq_dma, RING_PAGES, gsp_head, &frame[..len]).unwrap();
        host.regs.insert(msgq_head_reg(0).unwrap(), gsp_head);

        let cfg = GspBootConfig {
            boot_id,
            fb_size: 16 << 30,
            wpr_meta_dma: 0x0000_0001_2345_6000,
            radix3_elf_dma: 0x0000_0002_0000_0000,
            bootloader_dma: 0x0000_0002_1000_0000,
            bootloader_size: 0x1_0000,
            signature_dma: 0x0000_0002_2000_0000,
            crash_report_dma: 0x0000_0002_3000_0000,
            crash_report_size: 0x1000,
            ring_pages: RING_PAGES,
            max_poll_iters: 16,
            confidential_compute: false,
        };
        let plan = prepare_gsp_boot(&elf, &cfg, &mut wpr_meta, GspAbiVersion::R580)
            .expect("split-queue plan");
        let outcome = match execute_gsp_boot(
            &mut host,
            plan,
            &cfg,
            &mut cmdq,
            &mut msgq,
            &mut scratch,
        ) {
            Ok(outcome) => outcome,
            Err(status) => panic!(
                "split-queue boot failed {status:?}: publishes {} refreshes {} heads {} published-heads {}",
                host.publishes, host.refreshes, host.head_writes, host.published_head_writes
            ),
        };

        assert!(outcome.init_done_received);
        assert_eq!(outcome.indices.phase, BootPhase::Ready);
        assert_eq!(outcome.sequencer_cmds_executed, 1);
        assert_eq!(host.publishes, 4);
        assert_eq!(host.published_head_writes, 4);
        assert_eq!(host.head_writes, 5); // execute_gsp_boot resets the head once.
        assert!(host.refreshes >= 2);
        assert_ne!(host.cmdq_dma, vec![0u8; host.cmdq_dma.len()]);
    }

    #[allow(clippy::too_many_arguments)]
    fn push_gsp_to_cpu(
        io: &mut MockGspBar0,
        msgq_ring: &mut [u8],
        ring_pages: u32,
        gsp_head: &mut u32,
        seq: u32,
        function: u32,
        status: u32,
        payload: &[u8],
    ) {
        let mut frame = vec![0u8; MSG_PAGE_BYTES];
        let mut rpc = RpcHeader::request(function, payload.len() as u32, seq, 0);
        rpc.rpc_result = status;
        rpc.rpc_result_private = 0;
        let (len, _) = pack_message(&mut frame, seq, &rpc, payload).unwrap();
        *gsp_head = write_ring_pages(msgq_ring, ring_pages, *gsp_head, &frame[..len]).unwrap();
        io.regs.insert(msgq_head_reg(0).unwrap(), *gsp_head);
    }

    #[test]
    fn full_gsp_boot_sequencer_and_rm_control_roundtrip() {
        const RING_PAGES: u32 = 4;
        let mut io = MockGspBar0::new();
        let mut cmdq = vec![0u8; (RING_PAGES as usize) * MSG_PAGE_BYTES];
        let mut msgq = vec![0u8; (RING_PAGES as usize) * MSG_PAGE_BYTES];
        let mut scratch = vec![0u8; 2 * MSG_PAGE_BYTES];
        let mut idx = RingIndices::new(RING_PAGES);
        let mut gsp_msg_head = 0u32;

        // 1. Outbound GSP_SET_SYSTEM_INFO + SET_REGISTRY
        assert_eq!(idx.phase, BootPhase::Reset);
        send_rpc(
            &mut io,
            &mut idx,
            0,
            &mut cmdq,
            &mut scratch,
            func::GSP_SET_SYSTEM_INFO,
            &[0; 16],
            0,
        )
        .unwrap();
        assert_eq!(idx.phase, BootPhase::SystemInfoSent);
        assert_eq!(io.regs[&cmdq_head_reg(0).unwrap()], 1);

        send_rpc(
            &mut io,
            &mut idx,
            0,
            &mut cmdq,
            &mut scratch,
            func::SET_REGISTRY,
            &[0; 8],
            0,
        )
        .unwrap();
        assert_eq!(idx.phase, BootPhase::RegistrySent);
        assert_eq!(io.regs[&cmdq_head_reg(0).unwrap()], 2);
        // Simulate GSP consuming both commands
        io.regs.insert(NV_PGSP_CMDQ_TAIL_0, 2);

        // 2. Inbound GSP_RUN_CPU_SEQUENCER (`rpc_run_cpu_sequencer_v17_00`, 0x28 header + 3 dwords)
        // writing 0x110040 = 0xCAFEBABE
        let mut seq_payload = vec![0u8; 0x28 + 12];
        seq_payload[0..4].copy_from_slice(&4u32.to_le_bytes()); // bufferSizeDWord
        seq_payload[4..8].copy_from_slice(&3u32.to_le_bytes()); // cmdIndex (3 dwords)
        seq_payload[0x28..0x2c].copy_from_slice(&opcode::REG_WRITE.to_le_bytes());
        seq_payload[0x2c..0x30].copy_from_slice(&0x0011_0040u32.to_le_bytes());
        seq_payload[0x30..0x34].copy_from_slice(&0xCAFE_BABEu32.to_le_bytes());
        push_gsp_to_cpu(
            &mut io,
            &mut msgq,
            RING_PAGES,
            &mut gsp_msg_head,
            0,
            event::GSP_RUN_CPU_SEQUENCER,
            0,
            &seq_payload,
        );

        let (_, rpc, plen) = recv_rpc(&mut io, &mut idx, 0, &mut msgq, &mut scratch)
            .unwrap()
            .unwrap();
        let pstart = MSG_ELEM_HEADER_BYTES + RPC_HEADER_BYTES;
        let ran = dispatch_sequencer_event(&mut io, &rpc, &scratch[pstart..pstart + plen]).unwrap();
        assert_eq!(ran, 1);
        assert_eq!(io.regs[&0x0011_0040], 0xCAFE_BABE);

        // 3. Inbound GSP_INIT_DONE -> GET_GSP_STATIC_INFO -> GSP_INIT_POST_OBJGPU -> Ready
        push_gsp_to_cpu(
            &mut io,
            &mut msgq,
            RING_PAGES,
            &mut gsp_msg_head,
            1,
            event::GSP_INIT_DONE,
            0,
            &[],
        );
        recv_rpc(&mut io, &mut idx, 0, &mut msgq, &mut scratch)
            .unwrap()
            .unwrap();
        assert_eq!(idx.phase, BootPhase::InitDoneReceived);

        send_rpc(
            &mut io,
            &mut idx,
            0,
            &mut cmdq,
            &mut scratch,
            func::GET_GSP_STATIC_INFO,
            &[],
            0,
        )
        .unwrap();
        assert_eq!(idx.phase, BootPhase::StaticInfoReceived);
        io.regs.insert(NV_PGSP_CMDQ_TAIL_0, 3);

        // Wraps around ring page 3 -> 0!
        send_rpc(
            &mut io,
            &mut idx,
            0,
            &mut cmdq,
            &mut scratch,
            func::GSP_INIT_POST_OBJGPU,
            &[],
            0,
        )
        .unwrap();
        assert_eq!(idx.phase, BootPhase::Ready);
        assert_eq!(idx.tx_head, 0);
        io.regs.insert(NV_PGSP_CMDQ_TAIL_0, 0);

        // 4. Synchronous GSP_RM_CONTROL (0x4c) round-trip
        let mut ctrl_buf = [0u8; RM_CONTROL_HEADER_BYTES + 4];
        RmControlHeader {
            client: 0xc1d0_0001,
            object: 0x0001_0002,
            cmd: 0x2080_0101,
            status: 0,
            params_size: 4,
        }
        .encode(&[1, 2, 3, 4], &mut ctrl_buf)
        .unwrap();
        let seq = send_rpc(
            &mut io,
            &mut idx,
            0,
            &mut cmdq,
            &mut scratch,
            func::GSP_RM_CONTROL,
            &ctrl_buf,
            0,
        )
        .unwrap();
        assert_eq!(seq, 4);
        push_gsp_to_cpu(
            &mut io,
            &mut msgq,
            RING_PAGES,
            &mut gsp_msg_head,
            seq,
            func::GSP_RM_CONTROL,
            0,
            &ctrl_buf,
        );
        let (rseq, rrpc, _) = recv_rpc(&mut io, &mut idx, 0, &mut msgq, &mut scratch)
            .unwrap()
            .unwrap();
        assert_eq!(rseq, seq);
        assert_eq!(rrpc.status(), NvStatus::OK);
    }

    /// Sparse in-memory payload destination mirroring the kernel DMA sink.
    #[derive(Default)]
    struct VecPayloadSink {
        radix3: std::vec::Vec<u8>,
        radix3_data: std::vec::Vec<u8>,
        signature: std::vec::Vec<u8>,
        crash: std::vec::Vec<u8>,
        bootloader: std::vec::Vec<u8>,
    }

    impl GspPayloadSink for VecPayloadSink {
        fn write(
            &mut self,
            buffer: GspPayloadBuffer,
            offset: u64,
            bytes: &[u8],
        ) -> Result<(), NvStatus> {
            let target = match buffer {
                GspPayloadBuffer::Radix3 => &mut self.radix3,
                GspPayloadBuffer::Radix3Data => &mut self.radix3_data,
                GspPayloadBuffer::Signature => &mut self.signature,
                GspPayloadBuffer::CrashReport => &mut self.crash,
                GspPayloadBuffer::Bootloader => &mut self.bootloader,
            };
            let at = offset as usize;
            if target.len() < at + bytes.len() {
                target.resize(at + bytes.len(), 0);
            }
            target[at..at + bytes.len()].copy_from_slice(bytes);
            Ok(())
        }
    }

    #[test]
    fn boot_payloads_build_radix3_tables_and_copy_sections() {
        let boot_id = BootId::from_pmc_boot(0x1620_00a1, 0x1620_0000);
        // Deliberately not page-aligned: the last data page must be zero-padded, which a
        // page-sized image would not exercise.
        let fwimage_len = 0x2001;
        let elf = build_sim_gsp_elf(b"580.178.04\0", ".fwsignature_tu10x", fwimage_len);
        let sizes = boot_payload_sizes(&elf, boot_id, false, GspAbiVersion::R580).unwrap();
        assert_eq!(sizes.fwimage_bytes, fwimage_len as u64);
        assert_eq!(sizes.radix3_total_bytes, 6 * 0x1000);
        assert_eq!(sizes.signature_bytes, 64);
        assert_eq!(sizes.signature_alloc_bytes, 256);

        let base = 0x0000_0002_0000_0000u64;
        let layout = GspRadix3Layout::compute(fwimage_len as u64).unwrap();
        let runs = [PageRun::new(
            base + layout.data_offset(),
            layout.num_pages * 0x1000,
        )];
        let mut sink = VecPayloadSink::default();
        let mut scratch = vec![0xffu8; 0x1000];
        let written = write_boot_payloads(
            &elf,
            boot_id,
            false,
            GspAbiVersion::R580,
            base,
            &runs,
            &mut scratch,
            &mut sink,
            None,
        )
        .expect("payloads");
        assert_eq!(written, sizes);

        let entry = |buf: &[u8], index: usize| {
            u64::from_le_bytes(buf[index * 8..index * 8 + 8].try_into().unwrap())
        };
        // Level 0 maps the level-1 page, level 1 the level-2 page, level 2 the data pages.
        assert_eq!(entry(&sink.radix3, 0), base + 0x1000);
        assert_eq!(entry(&sink.radix3[0x1000..], 0), base + 0x2000);
        let lvl2 = &sink.radix3[0x2000..0x3000];
        assert_eq!(entry(lvl2, 0), base + 0x3000);
        assert_eq!(entry(lvl2, 1), base + 0x4000);
        assert_eq!(entry(lvl2, 2), base + 0x5000);
        assert_eq!(entry(lvl2, 3), 0);

        // The page-table buffer holds only the tables; `.fwimage` goes to the data buffer,
        // whose tail page stays zero.
        assert_eq!(sink.radix3.len(), layout.pt_bytes as usize);
        assert_eq!(sink.radix3_data.len(), 0x3000);
        assert_eq!(&sink.radix3_data[..fwimage_len], vec![0x5au8; fwimage_len]);
        // 0xfff bytes of zero padding, not the empty slice a page-aligned image gives.
        assert!(sink.radix3_data[fwimage_len..].iter().all(|b| *b == 0));

        // Signature is copied and zero padded to the 256-byte Booter DMA alignment.
        assert_eq!(sink.signature.len(), 256);
        assert_eq!(&sink.signature[..64], &[0xa5u8; 64]);
        assert!(sink.signature[64..].iter().all(|b| *b == 0));
        assert_eq!(sink.crash, vec![0u8; GSP_CRASH_REPORT_BYTES as usize]);
    }

    #[test]
    fn boot_payloads_write_the_turing_bootloader_image() {
        let boot_id = BootId::from_pmc_boot(0x1620_00a1, 0x1620_0000);
        let elf = build_sim_gsp_elf(b"580.178.04\0", ".fwsignature_tu10x", 0x2000);
        let ucode =
            crate::gpu::gsp_ucode::bootloader_for(GspFirmwareChipFamily::from_boot_id(&boot_id))
                .expect("turing bootloader");
        let mut sink = VecPayloadSink::default();
        let mut scratch = vec![0u8; 0x1000];
        let layout = GspRadix3Layout::compute(0x2000).unwrap();
        let runs = [PageRun::new(
            0x2_0000_0000 + layout.data_offset(),
            layout.num_pages * 0x1000,
        )];
        write_boot_payloads(
            &elf,
            boot_id,
            false,
            GspAbiVersion::R580,
            0x2_0000_0000,
            &runs,
            &mut scratch,
            &mut sink,
            Some(ucode),
        )
        .unwrap();
        assert_eq!(sink.bootloader, ucode.image.to_vec());
        assert_eq!(sink.bootloader.len(), 4096);
    }

    #[test]
    fn boot_payload_sizes_accept_a_release_of_the_sessions_abi_only() {
        let boot_id = BootId::from_pmc_boot(0x1620_00a1, 0x1620_0000);
        // 620.73.04 is a real R620 container: the release later 620 installs ship, and
        // the only one on disk on some of them.
        let elf_620_73 = build_sim_gsp_elf(b"620.73.04\0", ".fwsignature_tu10x", 0x2000);
        assert!(boot_payload_sizes(&elf_620_73, boot_id, false, GspAbiVersion::R620).is_ok());
        assert_eq!(
            boot_payload_sizes(&elf_620_73, boot_id, false, GspAbiVersion::R580),
            Err(NvStatus(0x25))
        );
        // A release we know nothing about is still rejected under either ABI.
        let elf_unknown = build_sim_gsp_elf(b"550.000.00\0", ".fwsignature_tu10x", 0x2000);
        for abi in [GspAbiVersion::R580, GspAbiVersion::R620] {
            assert_eq!(
                boot_payload_sizes(&elf_unknown, boot_id, false, abi),
                Err(NvStatus(0x25))
            );
        }
    }

    fn build_sim_gsp_elf(
        version: &[u8],
        sig_section: &str,
        fwimage_len: usize,
    ) -> std::vec::Vec<u8> {
        let fwimage = vec![0x5au8; fwimage_len];
        let sig = [0xa5u8; 64];
        let mut shstrtab = std::vec::Vec::new();
        shstrtab.push(0);
        let off_name_img = shstrtab.len() as u32;
        shstrtab.extend_from_slice(b".fwimage\0");
        let off_name_ver = shstrtab.len() as u32;
        shstrtab.extend_from_slice(b".fwversion\0");
        let off_name_sig = shstrtab.len() as u32;
        shstrtab.extend_from_slice(sig_section.as_bytes());
        shstrtab.push(0);
        let off_name_str = shstrtab.len() as u32;
        shstrtab.extend_from_slice(b".shstrtab\0");

        let mut buf = vec![0u8; 64];
        buf[0..4].copy_from_slice(b"\x7fELF");
        buf[4] = 2; // ELFCLASS64
        buf[5] = 1; // ELFDATA2LSB
        buf[6] = 1;

        let off_img = buf.len();
        buf.extend_from_slice(&fwimage);
        let off_ver = buf.len();
        buf.extend_from_slice(version);
        let off_sig = buf.len();
        buf.extend_from_slice(&sig);
        let off_str = buf.len();
        buf.extend_from_slice(&shstrtab);

        let shoff = buf.len();
        buf[40..48].copy_from_slice(&(shoff as u64).to_le_bytes());
        buf[58..60].copy_from_slice(&64u16.to_le_bytes());
        buf[60..62].copy_from_slice(&5u16.to_le_bytes());
        buf[62..64].copy_from_slice(&4u16.to_le_bytes());

        let push_shdr =
            |buf: &mut std::vec::Vec<u8>, name_off: u32, sh_type: u32, off: usize, sz: usize| {
                let mut h = [0u8; 64];
                h[0..4].copy_from_slice(&name_off.to_le_bytes());
                h[4..8].copy_from_slice(&sh_type.to_le_bytes());
                h[24..32].copy_from_slice(&(off as u64).to_le_bytes());
                h[32..40].copy_from_slice(&(sz as u64).to_le_bytes());
                buf.extend_from_slice(&h);
            };
        push_shdr(&mut buf, 0, 0, 0, 0);
        push_shdr(&mut buf, off_name_img, 1, off_img, fwimage.len());
        push_shdr(&mut buf, off_name_ver, 1, off_ver, version.len());
        push_shdr(&mut buf, off_name_sig, 1, off_sig, sig.len());
        push_shdr(&mut buf, off_name_str, 3, off_str, shstrtab.len());
        buf
    }

    fn run_arch_boot_and_rm_control_loopback(
        pmc_boot_0: u32,
        pmc_boot_42: u32,
        expected_fw_file: &str,
        sig_section: &str,
        expected_vga_ws: u64,
        fb_size: u64,
    ) {
        const RING_PAGES: u32 = 8;
        let boot_id = BootId::from_pmc_boot(pmc_boot_0, pmc_boot_42);
        let fw_family = GspFirmwareChipFamily::from_boot_id(&boot_id);
        assert_eq!(
            crate::gpu::gsp_image::firmware_filename(fw_family),
            Some(expected_fw_file)
        );
        let elf = build_sim_gsp_elf(b"580.178.04\0", sig_section, 0x1_0000);
        let mut io = MockGspBar0::new();
        let mut cmdq = vec![0u8; (RING_PAGES as usize) * MSG_PAGE_BYTES];
        let mut msgq = vec![0u8; (RING_PAGES as usize) * MSG_PAGE_BYTES];
        let mut scratch = vec![0u8; 2 * MSG_PAGE_BYTES];
        let mut wpr_meta = GspFwWprMeta::zeroed();
        let mut gsp_msg_head = 0u32;

        // Pre-load GSP->CPU message queue with GSP_RUN_CPU_SEQUENCER + GSP_INIT_DONE
        // (simulating GSP firmware responding once boot handoff completes).
        let mut seq_payload = vec![0u8; 0x28 + 28];
        seq_payload[0..4].copy_from_slice(&8u32.to_le_bytes()); // bufferSizeDWord
        seq_payload[4..8].copy_from_slice(&7u32.to_le_bytes()); // cmdIndex (3 + 4 dwords)
                                                                // REG_WRITE 0x110080 = 0x1234_00ff
        seq_payload[0x28..0x2c].copy_from_slice(&opcode::REG_WRITE.to_le_bytes());
        seq_payload[0x2c..0x30].copy_from_slice(&0x0011_0080u32.to_le_bytes());
        seq_payload[0x30..0x34].copy_from_slice(&0x1234_00ffu32.to_le_bytes());
        // REG_MODIFY 0x110080 mask=0xff val=0x5a -> 0x1234_005a
        seq_payload[0x34..0x38].copy_from_slice(&opcode::REG_MODIFY.to_le_bytes());
        seq_payload[0x38..0x3c].copy_from_slice(&0x0011_0080u32.to_le_bytes());
        seq_payload[0x3c..0x40].copy_from_slice(&0x0000_00ffu32.to_le_bytes());
        seq_payload[0x40..0x44].copy_from_slice(&0x0000_005au32.to_le_bytes());

        push_gsp_to_cpu(
            &mut io,
            &mut msgq,
            RING_PAGES,
            &mut gsp_msg_head,
            0,
            event::GSP_RUN_CPU_SEQUENCER,
            0,
            &seq_payload,
        );
        push_gsp_to_cpu(
            &mut io,
            &mut msgq,
            RING_PAGES,
            &mut gsp_msg_head,
            1,
            event::GSP_INIT_DONE,
            0,
            &[],
        );

        let wpr_dma = 0x0000_0001_2345_6000u64;
        let cfg = GspBootConfig {
            boot_id,
            fb_size,
            wpr_meta_dma: wpr_dma,
            radix3_elf_dma: 0x0000_0002_0000_0000,
            bootloader_dma: 0x0000_0002_1000_0000,
            bootloader_size: 0x1_0000,
            signature_dma: 0x0000_0002_2000_0000,
            crash_report_dma: 0x0000_0002_3000_0000,
            crash_report_size: 0x4000,
            ring_pages: RING_PAGES,
            max_poll_iters: 16,
            confidential_compute: false,
        };

        let mut outcome = boot_gsp_rm(
            &mut io,
            &elf,
            &cfg,
            &mut wpr_meta,
            &mut cmdq,
            &mut msgq,
            &mut scratch,
            GspAbiVersion::R580,
        )
        .expect("boot_gsp_rm must succeed");

        assert_eq!(wpr_meta.magic, crate::gpu::gsp_boot::GSP_FW_WPR_META_MAGIC);
        assert_eq!(wpr_meta.revision, 1);
        assert_eq!(wpr_meta.vga_workspace_size, expected_vga_ws);
        assert_eq!(io.regs[&NV_PGSP_FALCON_MAILBOX0], wpr_dma as u32);
        assert_eq!(io.regs[&NV_PGSP_FALCON_MAILBOX1], (wpr_dma >> 32) as u32);
        assert_eq!(io.regs[&0x0011_0080], 0x1234_005a);
        assert_eq!(outcome.sequencer_cmds_executed, 2);
        assert!(outcome.init_done_received);
        assert_eq!(outcome.indices.phase, BootPhase::Ready);
        assert_eq!(outcome.plan.radix3.num_pages, 16);

        // Synchronous GSP_RM_CONTROL loopback after reaching BootPhase::Ready
        io.regs.insert(NV_PGSP_CMDQ_TAIL_0, outcome.indices.tx_head);
        let mut ctrl_buf = [0u8; RM_CONTROL_HEADER_BYTES + 8];
        let payload_in = [0xde, 0xad, 0xbe, 0xef, 1, 2, 3, 4];
        RmControlHeader {
            client: 0xc1d0_0001,
            object: 0x0002_0001,
            cmd: 0x2080_1701,
            status: 0,
            params_size: 8,
        }
        .encode(&payload_in, &mut ctrl_buf)
        .unwrap();
        let seq = send_rpc(
            &mut io,
            &mut outcome.indices,
            0,
            &mut cmdq,
            &mut scratch,
            func::GSP_RM_CONTROL,
            &ctrl_buf,
            0,
        )
        .unwrap();
        push_gsp_to_cpu(
            &mut io,
            &mut msgq,
            RING_PAGES,
            &mut gsp_msg_head,
            seq,
            func::GSP_RM_CONTROL,
            0,
            &ctrl_buf,
        );
        let (rseq, rrpc, plen) =
            recv_rpc(&mut io, &mut outcome.indices, 0, &mut msgq, &mut scratch)
                .unwrap()
                .unwrap();
        assert_eq!(rseq, seq);
        assert_eq!(rrpc.function, func::GSP_RM_CONTROL);
        assert_eq!(rrpc.status(), NvStatus::OK);
        let pstart = MSG_ELEM_HEADER_BYTES + RPC_HEADER_BYTES;
        let (dec_hdr, dec_params) =
            RmControlHeader::decode(&scratch[pstart..pstart + plen]).unwrap();
        assert_eq!(dec_hdr.cmd, 0x2080_1701);
        assert_eq!(dec_params, &payload_in);
    }

    #[test]
    fn simulated_turing_ampere_ada_hopper_blackwell_boot_gsp_rm_and_rm_control() {
        // Turing TU102 (arch 0x16, impl 0x2) -> gsp_tu10x.bin, 1 MiB VGA workspace
        run_arch_boot_and_rm_control_loopback(
            0x1620_00a1,
            0x1620_0000,
            "nvidia/580.178.04/gsp_tu10x.bin",
            ".fwsignature_tu10x",
            0x10_0000,
            16 << 30,
        );
        // Ampere GA102 (arch 0x17, impl 0x2) -> gsp_ga10x.bin, 1 MiB VGA workspace
        run_arch_boot_and_rm_control_loopback(
            0x1720_00a1,
            0x1720_0000,
            "nvidia/580.178.04/gsp_ga10x.bin",
            ".fwsignature_ga10x",
            0x10_0000,
            24 << 30,
        );
        // Ada AD102 (arch 0x19, impl 0x2) -> gsp_ga10x.bin, 1 MiB VGA workspace
        run_arch_boot_and_rm_control_loopback(
            0x1920_00a1,
            0x1920_0000,
            "nvidia/580.178.04/gsp_ga10x.bin",
            ".fwsignature_ad10x",
            0x10_0000,
            24 << 30,
        );
        // Hopper GH100 (arch 0x18, impl 0x0) -> gsp_ga10x.bin, 128 KiB VGA workspace
        run_arch_boot_and_rm_control_loopback(
            0x1800_00a1,
            0x1800_0000,
            "nvidia/580.178.04/gsp_ga10x.bin",
            ".fwsignature_gh100",
            0x2_0000,
            80 << 30,
        );
        // Blackwell GB100 (arch 0x1a, impl 0x0) -> gsp_ga10x.bin, 128 KiB VGA workspace
        run_arch_boot_and_rm_control_loopback(
            0x1a00_00a1,
            0x1a00_0000,
            "nvidia/580.178.04/gsp_ga10x.bin",
            ".fwsignature_gb10x",
            0x2_0000,
            96 << 30,
        );
        // Blackwell GB202 (arch 0x1b, impl 0x2) -> gsp_ga10x.bin, 128 KiB VGA workspace
        run_arch_boot_and_rm_control_loopback(
            0x1b20_00a1,
            0x1b20_0000,
            "nvidia/580.178.04/gsp_ga10x.bin",
            ".fwsignature_gb20x",
            0x2_0000,
            32 << 30,
        );
        // Blackwell SoC GB20B (arch 0x1b, impl 0xb) -> gsp_ga10x.bin, 0 VGA workspace (`_nv041390rm`)
        run_arch_boot_and_rm_control_loopback(
            0x1bb0_00a1,
            0x1bb0_0000,
            "nvidia/580.178.04/gsp_ga10x.bin",
            ".fwsignature_gb20x",
            0,
            32 << 30,
        );
    }

    #[test]
    fn boot_gsp_rm_rejects_pre_gsp_wrong_version_and_timeout() {
        let mut io = MockGspBar0::new();
        let mut cmdq = vec![0u8; 4 * MSG_PAGE_BYTES];
        let mut msgq = vec![0u8; 4 * MSG_PAGE_BYTES];
        let mut scratch = vec![0u8; 2 * MSG_PAGE_BYTES];
        let mut wpr_meta = GspFwWprMeta::zeroed();
        let elf_ok = build_sim_gsp_elf(b"580.178.04\0", ".fwsignature_tu10x", 0x4000);
        let elf_bad_ver = build_sim_gsp_elf(b"550.000.00\0", ".fwsignature_tu10x", 0x4000);

        // Pre-GSP Volta GV100 rejected with NOT_SUPPORTED
        let gv100_cfg = GspBootConfig {
            boot_id: BootId::from_pmc_boot(0x1400_00a1, 0x1401_0000),
            fb_size: 16 << 30,
            wpr_meta_dma: 0x1000_0000,
            radix3_elf_dma: 0x2000_0000,
            bootloader_dma: 0x2100_0000,
            bootloader_size: 0x1_0000,
            signature_dma: 0x2200_0000,
            crash_report_dma: 0x2300_0000,
            crash_report_size: 0x4000,
            ring_pages: 4,
            max_poll_iters: 4,
            confidential_compute: false,
        };
        assert_eq!(
            boot_gsp_rm(
                &mut io,
                &elf_ok,
                &gv100_cfg,
                &mut wpr_meta,
                &mut cmdq,
                &mut msgq,
                &mut scratch,
                GspAbiVersion::R580
            ),
            Err(NvStatus::NOT_SUPPORTED)
        );

        // Wrong firmware version rejected with NV_ERR_INVALID_DATA (0x25)
        let tu102_cfg = GspBootConfig {
            boot_id: BootId::from_pmc_boot(0x1620_00a1, 0x1620_0000),
            ..gv100_cfg
        };
        assert_eq!(
            boot_gsp_rm(
                &mut io,
                &elf_bad_ver,
                &tu102_cfg,
                &mut wpr_meta,
                &mut cmdq,
                &mut msgq,
                &mut scratch,
                GspAbiVersion::R580
            ),
            Err(NvStatus(0x25))
        );

        // Empty status queue times out with NV_ERR_TIMEOUT (0x65)
        assert_eq!(
            boot_gsp_rm(
                &mut io,
                &elf_ok,
                &tu102_cfg,
                &mut wpr_meta,
                &mut cmdq,
                &mut msgq,
                &mut scratch,
                GspAbiVersion::R580
            ),
            Err(NvStatus(0x65))
        );
        assert!(io.delays >= 40);
    }

    #[test]
    fn fragmented_continuation_record_and_nocat_event_over_ring_transport() {
        const RING_PAGES: u32 = 8;
        let mut io = MockGspBar0::new();
        let mut cmdq = vec![0u8; (RING_PAGES as usize) * MSG_PAGE_BYTES];
        let mut msgq = vec![0u8; (RING_PAGES as usize) * MSG_PAGE_BYTES];
        let mut scratch = vec![0u8; 2 * MSG_PAGE_BYTES];
        let mut idx = RingIndices::new(RING_PAGES);
        let mut gsp_msg_head = 0u32;

        // Send a 300-byte SET_REGISTRY payload fragmented with max_rpc_bytes=0x80 (4 packets).
        let mut big_payload = [0u8; 300];
        for (i, b) in big_payload.iter_mut().enumerate() {
            *b = (i as u8).wrapping_mul(13).wrapping_add(7);
        }
        let (first_seq, pkts) = send_rpc_fragmented(
            &mut io,
            &mut idx,
            0,
            &mut cmdq,
            &mut scratch,
            func::SET_REGISTRY,
            &big_payload,
            0,
            0x80,
        )
        .unwrap();
        assert_eq!(first_seq, 0);
        assert_eq!(pkts, 4);
        assert_eq!(idx.tx_head, 4);

        // Push fragmented response (primary + 3 CONTINUATION_RECORDs) into msgq and reassemble.
        let mut split =
            ContinuationSplitter::new(func::SET_REGISTRY, &big_payload, first_seq, 0, 0x80)
                .unwrap();
        while let Some((hdr, chunk)) = split.next_chunk() {
            push_gsp_to_cpu(
                &mut io,
                &mut msgq,
                RING_PAGES,
                &mut gsp_msg_head,
                hdr.sequence,
                hdr.function,
                0,
                chunk,
            );
        }
        let mut reassembled = [0u8; 300];
        let (st, n) = recv_rpc_reassembled(
            &mut io,
            &mut idx,
            0,
            &mut msgq,
            &mut scratch,
            func::SET_REGISTRY,
            first_seq,
            &mut reassembled,
        )
        .unwrap();
        assert_eq!(st, NvStatus::OK);
        assert_eq!(n, 300);
        assert_eq!(reassembled, big_payload);

        // Test wait_for_rm_init_done with intervening GSP_POST_NOCAT_RECORD (0x1020)
        let mut nocat = [0u8; crate::gpu::gsp_rpc::GSP_POST_NOCAT_RECORD_MIN_BYTES];
        nocat[0x08..0x10].copy_from_slice(&0x1234_5678u64.to_le_bytes());
        nocat[0x10] = 4;
        nocat[0x14..0x18].copy_from_slice(&0x55u32.to_le_bytes());
        push_gsp_to_cpu(
            &mut io,
            &mut msgq,
            RING_PAGES,
            &mut gsp_msg_head,
            4,
            event::GSP_POST_NOCAT_RECORD,
            0,
            &nocat,
        );
        push_gsp_to_cpu(
            &mut io,
            &mut msgq,
            RING_PAGES,
            &mut gsp_msg_head,
            5,
            event::GSP_INIT_DONE,
            0,
            &[],
        );
        let summary =
            wait_for_rm_init_done(&mut io, &mut idx, 0, &mut msgq, &mut scratch, 8).unwrap();
        assert_eq!(summary.nocat_records_seen, 1);
        assert_eq!(summary.last_nocat.unwrap().timestamp, 0x1234_5678);
        assert_eq!(summary.last_nocat.unwrap().error_code, 0x55);
    }

    #[test]
    fn boot_gsp_rm_r620_uses_620_mctp_framing_end_to_end() {
        use crate::gpu::gsp_rpc::{MCTP_MAGIC, MSG_ELEM_HDR_620_NO_ENC};
        const RING_PAGES: u32 = 8;
        let elf = build_sim_gsp_elf(b"620.73.04\0", ".fwsignature_tu10x", 0x2000);
        let mut io = MockGspBar0::new();
        let mut cmdq = vec![0u8; RING_PAGES as usize * MSG_PAGE_BYTES];
        let mut msgq = vec![0u8; RING_PAGES as usize * MSG_PAGE_BYTES];
        let mut scratch = vec![0u8; MSG_PAGE_BYTES];
        let mut wpr_meta = GspFwWprMeta::zeroed();

        // Pre-load a 620 MCTP/NVDM-framed GSP_INIT_DONE event into msgq page 0.
        let mut rpc = RpcHeader::request(event::GSP_INIT_DONE, 0, 0, 0);
        rpc.rpc_result = 0;
        let mut pkt = [0u8; MSG_PAGE_BYTES];
        let (pkt_len, _pages) = pack_message_620(&mut pkt, 0, &rpc, &[], false, None).unwrap();
        assert!(pkt_len >= MSG_ELEM_HDR_620_NO_ENC + RPC_HEADER_BYTES);
        msgq[..MSG_PAGE_BYTES].copy_from_slice(&pkt);
        io.regs.insert(msgq_head_reg(0).unwrap(), 1);

        let cfg = GspBootConfig {
            boot_id: BootId::from_pmc_boot(0x1620_00a1, 0x1620_0000),
            fb_size: 16 * 1024 * 1024 * 1024,
            wpr_meta_dma: 0x1_0000_0000,
            radix3_elf_dma: 0x1_1000_0000,
            bootloader_dma: 0x1_2000_0000,
            bootloader_size: 0x1000,
            signature_dma: 0x1_3000_0000,
            crash_report_dma: 0x1_4000_0000,
            crash_report_size: GSP_CRASH_REPORT_BYTES as u32,
            ring_pages: RING_PAGES,
            max_poll_iters: 8,
            confidential_compute: false,
        };

        let outcome = boot_gsp_rm(
            &mut io,
            &elf,
            &cfg,
            &mut wpr_meta,
            &mut cmdq,
            &mut msgq,
            &mut scratch,
            GspAbiVersion::R620,
        )
        .expect("620 boot succeeds");
        assert_eq!(outcome.indices.phase, BootPhase::Ready);
        assert!(outcome.init_done_received);
        assert_eq!(outcome.indices.tx_head, 4);

        // Every boot RPC emitted on cmdq must carry the 620 MCTP_MAGIC header (not R580).
        for page in 0..4usize {
            let off = page * MSG_PAGE_BYTES;
            let magic = u32::from_le_bytes(cmdq[off..off + 4].try_into().unwrap());
            assert_eq!(
                magic, MCTP_MAGIC,
                "cmdq page {page} must use 620 MCTP framing"
            );
        }
    }

    #[test]
    fn ring_indices_normalize_and_transport_detects_lost_gpu() {
        let mut idx = RingIndices::new(16);
        idx.tx_head = 20; // normalized = 4
        idx.rx_tail = 30; // normalized = 14
        assert_eq!(idx.tx_free_pages(24), 3); // tail=8 -> used=12 -> free=3
        assert_eq!(idx.rx_pending_pages(18), 4); // head=2, tail=14 -> 4 pending

        let mut io = MockGspBar0::new();
        io.regs.insert(NV_PGSP_CMDQ_TAIL_0, u32::MAX);
        io.regs.insert(msgq_head_reg(0).unwrap(), u32::MAX);
        let mut ring = vec![0u8; 16 * MSG_PAGE_BYTES];
        let mut scratch = vec![0u8; MSG_PAGE_BYTES];
        let mut idx2 = RingIndices::new(16);
        assert_eq!(
            send_rpc(&mut io, &mut idx2, 0, &mut ring, &mut scratch, 0x4c, &[], 0),
            Err(NvStatus(0x0f))
        );
        assert_eq!(
            recv_rpc(&mut io, &mut idx2, 0, &mut ring, &mut scratch),
            Err(NvStatus(0x0f))
        );
        assert_eq!(
            send_rpc_620(&mut io, &mut idx2, 0, &mut ring, &mut scratch, 0x4c, &[], 0),
            Err(NvStatus(0x0f))
        );
        assert_eq!(
            recv_rpc_620(&mut io, &mut idx2, 0, &mut ring, &mut scratch),
            Err(NvStatus(0x0f))
        );
    }
}
