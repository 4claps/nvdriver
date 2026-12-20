//! The values a channel puts into GPU-visible memory, as ordered write lists: the
//! page-directory words of the instance block, the RAMFC, runlist entries, and the
//! notification record. Pure functions; `rmapi::channel` hands the lists to its provider.
//!
//! Evidence: every list here is compared store by store with the executed original
//! (`rmapi::channel_oracle_tests`, record `target/rmapi/original-rmapi-channel.txt`): the
//! base words, the subcontext table of a subcontext-mode and of a legacy-mode channel, the
//! RAMFC slot sequence of `_nv028300rm` (values from `fifo::initialize_ramfc`), the USERD
//! words and the notification record. Runlist entries are `fifo::single_channel_runlist`
//! (the 16-byte formats of fifo.md 3.4); no schedule is in the record yet.
use crate::fifo::{self, RamfcParameters, RunlistChannel};
use crate::mmu::ramin::Aperture;
use crate::rmapi::channel::{ContextBuffer, Instance, PageDir, MAX_SUBCONTEXTS};
use crate::rmapi::status;
use nv_rs_abi::NvStatus;

/// Bytes `_nv028300rm` zeroes before the RAMFC slots (`_nv027933rm`).
pub const RAMFC_BYTES: u32 = 0x200;
/// Bytes `fifo::initialize_ramfc` works on (it also holds the words at 0x218..0x227).
pub const RAMFC_IMAGE_BYTES: usize = 0x228;

pub const RAMIN_PAGE_DIR_BASE_LO: u32 = 0x200;
pub const RAMIN_PAGE_DIR_BASE_HI: u32 = 0x204;
pub const RAMIN_ADR_LIMIT_LO: u32 = 0x208;
pub const RAMIN_ADR_LIMIT_HI: u32 = 0x20c;
pub const RAMIN_SC_PDB_VALID: u32 = 0x298;
/// `NV_RAMIN_SC_PAGE_DIR_BASE_*(i)`: word 168 + 4 i.
pub const RAMIN_SC_PAGE_DIR_BASE: u32 = 0x2a0;
/// RAMFC word that holds the VEID in bits 5:0 beyond the zeroed range.
pub const RAMFC_VEID_WORD: u32 = 0x218;

const PDB_TARGET_SYS_COHERENT: u32 = 2;
const PDB_VOLATILE: u32 = 1 << 2;
const PDB_FAULT_REPLAY_TEX: u32 = 1 << 4;
const PDB_FAULT_REPLAY_GCC: u32 = 1 << 5;
const PDB_VER2: u32 = 1 << 10;
const PDB_BIG_PAGE_64K: u32 = 1 << 11;
/// An invalid subcontext entry: target INVALID in the low word, and the high word the
/// trace shows beside it.
const SC_INVALID: (u32, u32) = (1, 1);

/// One step of an instance-block image.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Op<'a> {
    /// 32-bit stores `(byte offset, value)`, in this order.
    Write(&'a [(u32, u32)]),
    /// One 64-bit store.
    Write64 { offset: u32, value: u64 },
    /// The flush `kgmmuInstBlkInit_IMPL` ends with (`kbusFlush`).
    Flush,
    /// Read the word, clear the bits of `clear`, set those of `set`, store it.
    Modify { offset: u32, clear: u32, set: u32 },
}

/// The two words that name a page directory (`NV_RAMIN_PAGE_DIR_BASE_*` and the
/// per-subcontext copies, which share the layout).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PdbWords {
    pub lo: u32,
    pub hi: u32,
}

impl PdbWords {
    /// `kgmmuInstBlkPageDirBaseGet_GV100`: version-2 page tables with 64 KiB big
    /// pages; the fault-replay bits when the space takes replayable faults. A directory
    /// in system memory is taken as coherent and volatile (the original derives both
    /// from the descriptor; only the video memory case was observed).
    ///
    /// `maxwell` (GM10x, MMU v1 — hwtest 16 follow-up, stock 580 GM107 mmiotrace):
    /// the word carries only the address and the aperture — no VER2/64K bits, and no
    /// fault-replay bits either (replayable faults are a GV100 feature; the stock
    /// CUDA channels write `+0x200 = 0x00210000`, `+0x204 = 0`).
    pub fn new(directory: &PageDir, fault_replay: bool, maxwell: bool) -> Self {
        let mut lo = (directory.address as u32) & !0xfff;
        if directory.sysmem {
            lo |= PDB_TARGET_SYS_COHERENT | PDB_VOLATILE;
        }
        if !maxwell {
            lo |= PDB_VER2 | PDB_BIG_PAGE_64K;
            if fault_replay {
                lo |= PDB_FAULT_REPLAY_TEX | PDB_FAULT_REPLAY_GCC;
            }
        }
        Self {
            lo,
            hi: (directory.address >> 32) as u32,
        }
    }
}

/// The base words in the original's order (`kgmmuInstBlkInit_IMPL`): the address limit
/// (`(vaLimit & mask) | 0xfff`) as one 64-bit store at 0x208, then the directory, high
/// word first.
pub fn directory_words(
    base: PdbWords,
    limit: u64,
    sink: &mut dyn FnMut(Op) -> NvStatus,
) -> NvStatus {
    let result = sink(Op::Write64 {
        offset: RAMIN_ADR_LIMIT_LO,
        value: limit | 0xfff,
    });
    if result != status::OK {
        return result;
    }
    let result = sink(Op::Write(&[
        (RAMIN_PAGE_DIR_BASE_HI, base.hi),
        (RAMIN_PAGE_DIR_BASE_LO, base.lo),
    ]));
    if result != status::OK {
        return result;
    }
    sink(Op::Flush)
}

/// The directory words of the zombie-subcontext dummy page (`kfifoGetDummyPageMemDesc`):
/// video memory, version-2 format, 64 KiB big pages, no fault replay.
pub fn dummy_words(address: u64) -> PdbWords {
    PdbWords {
        lo: (address as u32 & !0xfff) | PDB_VER2 | PDB_BIG_PAGE_64K,
        hi: (address >> 32) as u32,
    }
}

/// The subcontext table: each of the 64 entries in turn, high word then low word (the
/// directory of a valid subcontext, 1 / 1 for an invalid one), each followed by a flush
/// (one `kgmmuInstBlkInit` per subcontext); then the valid mask, low word then high word. `space_of` gives the directory words of a valid subcontext.
pub fn subcontext_words(
    space_of: &dyn Fn(u32) -> Option<PdbWords>,
    sink: &mut dyn FnMut(Op) -> NvStatus,
) -> NvStatus {
    let mut valid = 0u64;
    for veid in 0..MAX_SUBCONTEXTS {
        let (lo, hi) = match space_of(veid) {
            Some(words) => {
                valid |= 1 << veid;
                (words.lo, words.hi)
            }
            None => SC_INVALID,
        };
        let offset = RAMIN_SC_PAGE_DIR_BASE + 16 * veid;
        let result = sink(Op::Write(&[(offset + 4, hi), (offset, lo)]));
        if result != status::OK {
            return result;
        }
        let result = sink(Op::Flush);
        if result != status::OK {
            return result;
        }
    }
    sink(Op::Write(&[
        (RAMIN_SC_PDB_VALID, valid as u32),
        (RAMIN_SC_PDB_VALID + 4, (valid >> 32) as u32),
    ]))
}

fn get(memory: &[u8], offset: u32) -> u32 {
    let offset = offset as usize;
    u32::from_le_bytes(memory[offset..offset + 4].try_into().unwrap())
}

/// The RAMFC slot sequence of `_nv028300rm` for the image `fifo::initialize_ramfc` built
/// in `memory` from `parameters`. The word at 0x218 lies beyond the zeroed range, so its
/// VEID field is a read-modify-write, as in the original.
pub fn ramfc_words(
    memory: &[u8; RAMFC_IMAGE_BYTES],
    parameters: &RamfcParameters,
    sink: &mut dyn FnMut(Op) -> NvStatus,
) -> NvStatus {
    let word = |offset: u32| (offset, get(memory, offset));
    let config = if parameters.flag_3f9 { 0x100 } else { 0 };
    // GP_BASE, GP_BASE_HI, GP_PUT, GP_GET; SIGNATURE; PB_HEADER; SUBDEVICE; the PBDMA
    // status word (+0x9c, hwtest 16: stock writes 0x100); ACQUIRE; the timeslice word;
    // the channel id; HCE_CTRL; the VEID.
    let result = sink(Op::Write(&[
        word(0x48),
        word(0x4c),
        word(0x00),
        word(0x14),
        word(0x10),
        word(0x84),
        word(0x94),
        word(0x9c),
        word(0x30),
        word(0xf8),
        word(0xe8),
        word(0xe4),
        word(0xfc),
    ]));
    if result != status::OK {
        return result;
    }
    let result = sink(Op::Modify {
        offset: RAMFC_VEID_WORD,
        clear: 0x3f,
        set: u32::from(parameters.veid),
    });
    if result != status::OK {
        return result;
    }
    // CONFIG in its three steps around the fault method buffer, then TARGET.
    let result = sink(Op::Write(&[(0xf4, config)]));
    if result != status::OK {
        return result;
    }
    if parameters.method_buffer.is_some() {
        let result = sink(Op::Write(&[word(0x220), word(0x224)]));
        if result != status::OK {
            return result;
        }
    }
    sink(Op::Write(&[
        (0xf4, config | 0x1000),
        word(0xf4),
        word(0xac),
    ]))
}

/// GP107 client RAMFC stores captured from NVIDIA's _nv028300rm.
pub(crate) fn gp107_ramfc(
    parameters: RamfcParameters,
    sink: &mut dyn FnMut(Op) -> NvStatus,
) -> NvStatus {
    if parameters.gpfifo_va >> 40 != 0
        || parameters.gpfifo_va & 7 != 0
        || !parameters.gpfifo_entries.is_power_of_two()
        || parameters.channel_id >= 4096
        || parameters.default_device >= 32
    {
        return status::INVALID_ARGUMENT;
    }
    let [base_lo, base_hi] =
        fifo::gpfifo_base_words(parameters.gpfifo_va, parameters.gpfifo_entries);
    let device_mask = if parameters.device_mask == 0 {
        1u32 << parameters.default_device
    } else {
        parameters.device_mask
    };
    sink(Op::Write(&[
        (0x48, base_lo),
        (0x4c, base_hi),
        (0x10, 0x0000_face),
        (0x84, 0x2040_0000),
        (0x94, 0x3000_0000 | (device_mask & 0xfff)),
        (0x30, fifo::acquire_word(parameters)),
        (0xf8, 0x1000_3080),
        (0xe8, u32::from(parameters.channel_id)),
        (0xe4, if parameters.privileged { 0x20 } else { 0 }),
        (0xf4, if parameters.flag_3f9 { 0x100 } else { 0 }),
        (0x9c, 0x100),
    ]))
}

/// TSG header of a runlist: type, timeslice, number of channel entries, group id.
pub fn runlist_header(timeout: u8, scale: u8, length: u32, group: u32) -> [u32; 4] {
    [
        1 | u32::from(scale & 0xf) << 16 | u32::from(timeout) << 24,
        length,
        group,
        0,
    ]
}

/// Channel entry of a runlist (`fifo::single_channel_runlist`, words 4..8) with explicit USERD aperture.
pub fn runlist_entry_with_aperture(
    userd: u64,
    userd_aperture: Aperture,
    instance: Instance,
    channel: u32,
    runqueue: u8,
) -> Option<[u32; 4]> {
    let words = fifo::single_channel_runlist(RunlistChannel {
        tsg: 0,
        channel: u16::try_from(channel).ok()?,
        runqueue,
        instance_address: instance.address,
        instance_aperture: instance.aperture,
        userd_address: userd,
        userd_aperture,
        timeslice_scale: 0,
        timeslice_timeout: 0,
    })
    .ok()?;
    Some([words[4], words[5], words[6], words[7]])
}

/// Channel entry of a runlist (`fifo::single_channel_runlist`, words 4..8). USERD is in
/// the client's video memory.
pub fn runlist_entry(
    userd: u64,
    instance: Instance,
    channel: u32,
    runqueue: u8,
) -> Option<[u32; 4]> {
    runlist_entry_with_aperture(userd, Aperture::Video, instance, channel, runqueue)
}

/// The stores that fill one `NvNotification` at `base`, in the order
/// `kchannelUpdateNotifierMem_IMPL` makes them: info16, info32, the two timestamp words,
/// status. Each item is (offset, value, bytes).
pub fn notification(
    base: u64,
    time: [u32; 2],
    info32: u32,
    info16: u16,
    status: u16,
) -> [(u64, u32, usize); 5] {
    [
        (base + 12, u32::from(info16), 2),
        (base + 8, info32, 4),
        (base, time[0], 4),
        (base + 4, time[1], 4),
        (base + 14, u32::from(status), 2),
    ]
}

/// The sum of 0x20801218: each buffer rounded up to its alignment, plus one alignment
/// whenever the alignment differs from the previous buffer's (starting from 0).
pub fn context_buffer_total(buffers: &[ContextBuffer]) -> u64 {
    let mut total = 0u64;
    let mut previous = 0u64;
    for buffer in buffers {
        if previous != buffer.alignment {
            total = total.wrapping_add(buffer.alignment);
            previous = buffer.alignment;
        }
        total = total.wrapping_add(if buffer.alignment != 0 {
            buffer.size.div_ceil(buffer.alignment) * buffer.alignment
        } else {
            buffer.size
        });
    }
    total
}

/// The context buffers a GP100 channel has under this driver, for 0x20801218: MAIN, one per
/// TSG (`gr_context_buffer_for_group`, page aligned, the only resource UVM's channel retain
/// gets), then the three global buffers the bind maps once per VA space (bundle, pagepool,
/// attribute; `global_mappings`). There is no patch, PM, privileged access map, FECS event or
/// preemption buffer to count. All are 4 KiB aligned, so NVIDIA's descending-alignment sort
/// keeps this order.
pub fn gp100_context_buffers(
    main_size: u64,
    globals: [u64; 3],
    buffers: &mut [ContextBuffer],
) -> usize {
    let sizes = [main_size, globals[0], globals[1], globals[2]];
    for (buffer, size) in buffers.iter_mut().zip(sizes) {
        *buffer = ContextBuffer {
            size,
            alignment: 0x1000,
        };
    }
    buffers.len().min(sizes.len())
}

/// GP107 allocation descriptors returned by NVIDIA's _nv041112rm.
/// FECS determines the size of the MAIN allocation.
pub fn gp107_context_buffers(main_size: u64, buffers: &mut [ContextBuffer]) -> usize {
    const SIZES: [u64; 9] = [
        0x2_0000, 0x15_0000, 0x1_0000, 0x8_0000, 0x8_0000, 0, 0x1000, 0x2000, 0x3000,
    ];
    for (index, (buffer, size)) in buffers.iter_mut().zip(SIZES).enumerate() {
        *buffer = ContextBuffer {
            size: if index == 5 { main_size } else { size },
            alignment: if index < 5 { 0x1_0000 } else { 0x1000 },
        };
    }
    buffers.len().min(SIZES.len())
}
