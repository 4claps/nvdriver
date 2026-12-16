//! GV100 (`VOLTA_DMA_COPY_A` / `0xC3B5`) physical-VRAM scrubber and copier pushbuffer encoder.
//!
//! Pure, `no_std`, zero-allocation method-stream encoder matching stock 580.178.04
//! `uvm_volta_ce.c` (`uvm_hal_volta_ce_memset_8`, `uvm_hal_volta_ce_memset_1`,
//! `uvm_hal_volta_ce_memcopy`, `uvm_hal_volta_ce_semaphore_release`), `clc3b5.h`,
//! `clc36f.h`, `clb06f.h`, and `cla06fsubch.h` bit-for-bit.

/// Fixed hardware subchannel for Copy Engine (`NVA06F_SUBCHANNEL_COPY_ENGINE`, `cla06fsubch.h:30`).
pub const SUBCH_CE: u32 = 4;

/// Volta Copy Engine class (`VOLTA_DMA_COPY_A`).
pub const CLASS_VOLTA_DMA_COPY_A: u32 = 0xc3b5;

/// `NVC36F_SET_OBJECT` (`clc36f.h:68`).
pub const METHOD_SET_OBJECT: u32 = 0x0000;
/// `NVC3B5_SET_SEMAPHORE_A/B/PAYLOAD` (`clc3b5.h:39-44`).
pub const METHOD_SET_SEMAPHORE_A: u32 = 0x0240;
pub const METHOD_SET_SEMAPHORE_B: u32 = 0x0244;
pub const METHOD_SET_SEMAPHORE_PAYLOAD: u32 = 0x0248;
/// `NVC3B5_SET_SRC_PHYS_MODE` / `SET_DST_PHYS_MODE` (`clc3b5.h:56-67`).
pub const METHOD_SET_SRC_PHYS_MODE: u32 = 0x0260;
pub const METHOD_SET_DST_PHYS_MODE: u32 = 0x0264;
/// `NVC3B5_SET_*_PHYS_MODE_TARGET_LOCAL_FB` (`0x0`).
pub const PHYS_MODE_LOCAL_FB: u32 = 0x0;
/// `NVC3B5_LAUNCH_DMA` (`clc3b5.h:68`).
pub const METHOD_LAUNCH_DMA: u32 = 0x0300;
/// `NVC3B5_OFFSET_IN_UPPER/LOWER` & `OFFSET_OUT_UPPER/LOWER` (`clc3b5.h:135-142`).
pub const METHOD_OFFSET_IN_UPPER: u32 = 0x0400;
pub const METHOD_OFFSET_OUT_UPPER: u32 = 0x0408;
/// `NVC3B5_LINE_LENGTH_IN` (`clc3b5.h:147`).
pub const METHOD_LINE_LENGTH_IN: u32 = 0x0418;
/// `NVC3B5_SET_REMAP_CONST_A/B/COMPONENTS` (`clc3b5.h:151-202`).
pub const METHOD_SET_REMAP_CONST_A: u32 = 0x0700;
pub const METHOD_SET_REMAP_CONST_B: u32 = 0x0704;
pub const METHOD_SET_REMAP_COMPONENTS: u32 = 0x0708;

/// `SET_REMAP_COMPONENTS` for 16-byte memset (`clc7b5.h:181-228`):
/// `DST_X=CONST_A(4) | DST_Y=CONST_B(5<<4) | DST_Z=CONST_A(4<<8) | DST_W=CONST_B(5<<12) | COMPONENT_SIZE=FOUR(3<<16) | NUM_DST_COMPONENTS=FOUR(3<<24)`.
pub const REMAP_COMPONENTS_16B: u32 = 4 | (5 << 4) | (4 << 8) | (5 << 12) | (3 << 16) | (3 << 24);

/// `SET_REMAP_COMPONENTS` for 8-byte memset (`uvm_volta_ce.c:294-297`):
/// `DST_X=CONST_A (4) | DST_Y=CONST_B (5<<4) | COMPONENT_SIZE=FOUR (3<<16) | NUM_DST_COMPONENTS=TWO (1<<24)`.
pub const REMAP_COMPONENTS_8B: u32 = 4 | (5 << 4) | (3 << 16) | (1 << 24);

/// `SET_REMAP_COMPONENTS` for 1-byte memset (`uvm_volta_ce.c:263-265`):
/// `DST_X=CONST_B (5) | COMPONENT_SIZE=ONE (0) | NUM_DST_COMPONENTS=ONE (0)`.
pub const REMAP_COMPONENTS_1B: u32 = 5;

/// `LAUNCH_DMA` bitfields (`clc3b5.h:68-134`).
pub const LAUNCH_DMA_TRANSFER_NONE: u32 = 0;
pub const LAUNCH_DMA_TRANSFER_PIPELINED: u32 = 1;
pub const LAUNCH_DMA_TRANSFER_NON_PIPELINED: u32 = 2;
pub const LAUNCH_DMA_FLUSH_ENABLE: u32 = 1 << 2;
pub const LAUNCH_DMA_SEMAPHORE_ONE_WORD: u32 = 1 << 3;
pub const LAUNCH_DMA_SRC_PITCH: u32 = 1 << 7;
pub const LAUNCH_DMA_DST_PITCH: u32 = 1 << 8;
pub const LAUNCH_DMA_REMAP_ENABLE: u32 = 1 << 10;
pub const LAUNCH_DMA_SRC_PHYSICAL: u32 = 1 << 12;
pub const LAUNCH_DMA_DST_PHYSICAL: u32 = 1 << 13;
/// `NVC3B5_LAUNCH_DMA_FLUSH_TYPE_SYS` (`0 << 25`): full L2 + sysmem visibility.
pub const LAUNCH_DMA_FLUSH_TYPE_SYS: u32 = 0;
/// `NVC5B5`/`NVC7B5_LAUNCH_DMA_DISABLE_PLC_TRUE` (`1 << 26`): Turing+ CBC-clearing memset
/// (`channel_utils.c:1162` `DRF_DEF(C5B5, _LAUNCH_DMA, _DISABLE_PLC, _TRUE)`).
pub const LAUNCH_DMA_DISABLE_PLC: u32 = 1 << 26;

/// Physical `LOCAL_FB` memset flags (no flush / with SYS flush).
pub const LAUNCH_DMA_PHYS_MEMSET: u32 = LAUNCH_DMA_TRANSFER_NON_PIPELINED
    | LAUNCH_DMA_SRC_PITCH
    | LAUNCH_DMA_DST_PITCH
    | LAUNCH_DMA_REMAP_ENABLE
    | LAUNCH_DMA_DST_PHYSICAL;
pub const LAUNCH_DMA_PHYS_MEMSET_FLUSH: u32 =
    LAUNCH_DMA_PHYS_MEMSET | LAUNCH_DMA_FLUSH_ENABLE | LAUNCH_DMA_FLUSH_TYPE_SYS;

/// Virtual-addressed memset flags (`DST_TYPE_VIRTUAL = 0`, matching OpenRM `bUseVasForCeCopy`
/// through `KIND_GENERIC_MEMORY_COMPRESSIBLE_DISABLE_PLC` PTEs).
pub const LAUNCH_DMA_VIRT_MEMSET: u32 = LAUNCH_DMA_TRANSFER_NON_PIPELINED
    | LAUNCH_DMA_SRC_PITCH
    | LAUNCH_DMA_DST_PITCH
    | LAUNCH_DMA_REMAP_ENABLE;
pub const LAUNCH_DMA_VIRT_MEMSET_FLUSH: u32 =
    LAUNCH_DMA_VIRT_MEMSET | LAUNCH_DMA_FLUSH_ENABLE | LAUNCH_DMA_FLUSH_TYPE_SYS;

/// Physical `LOCAL_FB -> LOCAL_FB` memcopy flags (no flush / with SYS flush).
pub const LAUNCH_DMA_PHYS_MEMCOPY: u32 = LAUNCH_DMA_TRANSFER_NON_PIPELINED
    | LAUNCH_DMA_SRC_PITCH
    | LAUNCH_DMA_DST_PITCH
    | LAUNCH_DMA_SRC_PHYSICAL
    | LAUNCH_DMA_DST_PHYSICAL;
pub const LAUNCH_DMA_PHYS_MEMCOPY_FLUSH: u32 =
    LAUNCH_DMA_PHYS_MEMCOPY | LAUNCH_DMA_FLUSH_ENABLE | LAUNCH_DMA_FLUSH_TYPE_SYS;

/// 1-word semaphore release with SYS flush (`uvm_volta_ce.c:66-69`).
pub const LAUNCH_DMA_SEMAPHORE_RELEASE_SYS: u32 = LAUNCH_DMA_TRANSFER_NONE
    | LAUNCH_DMA_FLUSH_ENABLE
    | LAUNCH_DMA_FLUSH_TYPE_SYS
    | LAUNCH_DMA_SEMAPHORE_ONE_WORD;

/// Maximum bytes transferred per single `LAUNCH_DMA` chunk (256 MiB).
/// For 8-byte memset this is `0x0200_0000` elements (~3.5 ms on GV100 HBM2), keeping every
/// CE submission short and responsive.
pub const MAX_CHUNK_BYTES: u64 = 0x1000_0000;

/// Maximum bytes transferred per single 16-byte remap `LAUNCH_DMA` chunk (512 MiB).
const MAX_CHUNK_16B_BYTES: u64 = 0x2000_0000;

/// Maximum bytes encoded in a single pushbuffer submission (1 GiB = 4 chunks, ~14 ms on GV100).
pub const MAX_PUSH_BYTES: u64 = 4 * MAX_CHUNK_BYTES;

/// Maximum dwords needed for any single push encoded by this module (<= 256 dwords = 1 KiB).
pub const MAX_PUSH_DWORDS: usize = 256;

/// Encodes a Type-1 incrementing method header (`UVM_METHOD_INC`, `uvm_push_macros.h:129-133`, `clb06f.h:193-208`).
#[inline]
pub const fn method_inc(subch: u32, method_byte_addr: u32, count: u32) -> u32 {
    (1u32 << 29)
        | ((count & 0x1fff) << 16)
        | ((subch & 0x7) << 13)
        | ((method_byte_addr >> 2) & 0xfff)
}

/// Encodes one 64-bit `NVC36F_GP_ENTRY` (`clc36f.h:262-278`) with `PRIV_KERNEL = 1`.
#[inline]
pub const fn encode_gpfifo_entry(pb_gpu_va: u64, dwords: u32) -> [u32; 2] {
    let gp0 = (pb_gpu_va as u32) & !3;
    let gp1 = (((pb_gpu_va >> 32) as u32) & 0xff) | (1u32 << 8) | ((dwords & 0x1f_ffff) << 10);
    [gp0, gp1]
}

/// Encodes one 64-bit `NVC56F_GP_ENTRY` (`clc56f.h:267-279`, `channel_utils.c:487-492`) with
/// `LEVEL_MAIN = 0` and `PRIV = 0` (for GSP-RM Turing+ CE scrubber channels).
#[inline]
pub const fn encode_gpfifo_entry_user(pb_gpu_va: u64, dwords: u32) -> [u32; 2] {
    let gp0 = (pb_gpu_va as u32) & !3;
    let gp1 = (((pb_gpu_va >> 32) as u32) & 0xff) | ((dwords & 0x1f_ffff) << 10);
    [gp0, gp1]
}

#[inline]
fn push_word(out: &mut [u32], len: &mut usize, word: u32) -> bool {
    if *len >= out.len() {
        return false;
    }
    out[*len] = word;
    *len += 1;
    true
}

#[inline]
fn push_semaphore_release(out: &mut [u32], len: &mut usize, sem_va: u64, seq: u32) -> bool {
    push_word(out, len, method_inc(SUBCH_CE, METHOD_SET_SEMAPHORE_A, 3))
        && push_word(out, len, ((sem_va >> 32) as u32) & 0x1_ffff)
        && push_word(out, len, sem_va as u32)
        && push_word(out, len, seq)
        && push_word(out, len, method_inc(SUBCH_CE, METHOD_LAUNCH_DMA, 1))
        && push_word(out, len, LAUNCH_DMA_SEMAPHORE_RELEASE_SYS)
}

/// The memset launches for `bytes` from `*cur` on, `max_chunk` bytes at most each: `OFFSET_OUT`, `LINE_LENGTH_IN`
/// (`chunk / elem` elements of the size the remap constants set) and `LAUNCH_DMA` (`launch.1` on the push's last
/// launch when `ends_push`, else `launch.0`). `*cur` ends past the range.
#[allow(clippy::too_many_arguments)]
fn push_memset_lines(
    out: &mut [u32],
    len: &mut usize,
    cur: &mut u64,
    bytes: u64,
    elem: u64,
    max_chunk: u64,
    launch: (u32, u32),
    ends_push: bool,
) -> bool {
    let mut rem = bytes;
    while rem > 0 {
        let chunk = rem.min(max_chunk);
        let is_last = chunk == rem && ends_push;
        let word = if is_last { launch.1 } else { launch.0 };
        if !push_word(out, len, method_inc(SUBCH_CE, METHOD_OFFSET_OUT_UPPER, 2))
            || !push_word(out, len, ((*cur >> 32) as u32) & 0x1_ffff)
            || !push_word(out, len, *cur as u32)
            || !push_word(out, len, method_inc(SUBCH_CE, METHOD_LINE_LENGTH_IN, 1))
            || !push_word(out, len, (chunk / elem) as u32)
            || !push_word(out, len, method_inc(SUBCH_CE, METHOD_LAUNCH_DMA, 1))
            || !push_word(out, len, word)
        {
            return false;
        }
        *cur = cur.wrapping_add(chunk);
        rem -= chunk;
    }
    true
}

/// The aligned part of a zero-fill: `SET_REMAP_CONST_A` (constants 0, `components`, i.e. `elem`-byte elements), then
/// [`push_memset_lines`]. Nothing when `bytes` is 0.
#[allow(clippy::too_many_arguments)]
fn push_memset_aligned(
    out: &mut [u32],
    len: &mut usize,
    cur: &mut u64,
    bytes: u64,
    components: u32,
    elem: u64,
    max_chunk: u64,
    launch: (u32, u32),
    ends_push: bool,
) -> bool {
    bytes == 0
        || (push_word(out, len, method_inc(SUBCH_CE, METHOD_SET_REMAP_CONST_A, 3))
            && push_word(out, len, 0)
            && push_word(out, len, 0)
            && push_word(out, len, components)
            && push_memset_lines(out, len, cur, bytes, elem, max_chunk, launch, ends_push))
}

/// The 1-byte tail of a zero-fill: `SET_REMAP_CONST_B` (constant 0, 1-byte elements), then [`push_memset_lines`]
/// up to the end of the push. Nothing when `bytes` is 0.
fn push_memset_tail(
    out: &mut [u32],
    len: &mut usize,
    cur: &mut u64,
    bytes: u64,
    launch: (u32, u32),
) -> bool {
    bytes == 0
        || (push_word(out, len, method_inc(SUBCH_CE, METHOD_SET_REMAP_CONST_B, 2))
            && push_word(out, len, 0)
            && push_word(out, len, REMAP_COMPONENTS_1B)
            && push_memset_lines(out, len, cur, bytes, 1, MAX_CHUNK_BYTES, launch, true))
}

/// Encodes channel initialization: `SET_OBJECT(copy_class)` on CE subchannel 4 + 1-word semaphore release.
pub fn encode_init_push_class(
    copy_class: u32,
    sem_va: u64,
    seq: u32,
    out: &mut [u32],
) -> Option<usize> {
    let mut len = 0usize;
    if !push_word(out, &mut len, method_inc(SUBCH_CE, METHOD_SET_OBJECT, 1))
        || !push_word(out, &mut len, copy_class)
        || !push_semaphore_release(out, &mut len, sem_va, seq)
    {
        return None;
    }
    Some(len)
}

/// Encodes channel initialization: `SET_OBJECT(0xC3B5)` on CE subchannel 4 + 1-word semaphore release.
pub fn encode_init_push(sem_va: u64, seq: u32, out: &mut [u32]) -> Option<usize> {
    encode_init_push_class(CLASS_VOLTA_DMA_COPY_A, sem_va, seq, out)
}

/// Encodes a virtual-addressed zero-fill (`DST_TYPE_VIRTUAL = 0`) using 8-byte `REMAP`
/// (with 1-byte tail if needed), optional Turing+ `DISABLE_PLC` (bit 26), and a SYS-flushed
/// 1-word semaphore release.
///
/// Matches OpenRM `channelFillCePb` (`channel_utils.c:801-1180`) when `bUseVasForCeCopy` maps
/// FB with `KIND_GENERIC_MEMORY_COMPRESSIBLE_DISABLE_PLC` (`0x09`) so one 360 GB/s CE pass
/// clears both DRAM and CBC compression metadata.
pub fn encode_virtual_memset_zero_push(
    dst_va: u64,
    bytes: u64,
    sem_va: u64,
    seq: u32,
    disable_plc: bool,
    out: &mut [u32],
) -> Option<(usize, u64)> {
    if bytes == 0 {
        return Some((0, 0));
    }
    let total = bytes.min(MAX_PUSH_BYTES);
    let end = dst_va.checked_add(total)?;
    if end > (1u64 << 49) {
        return None;
    }
    let aligned_bytes = if (dst_va & 15) == 0 { total & !15 } else { 0 };
    let tail_bytes = total - aligned_bytes;
    let plc_bit = if disable_plc {
        LAUNCH_DMA_DISABLE_PLC
    } else {
        0
    };
    let launch_mid = LAUNCH_DMA_VIRT_MEMSET | plc_bit;
    let launch_last = LAUNCH_DMA_VIRT_MEMSET_FLUSH | plc_bit;

    let mut len = 0usize;
    let mut cur = dst_va;
    // With 16-byte remap elements, a single `LAUNCH_DMA` covers up to 512 MiB
    // (`0x0200_0000 * 16`), matching full 128-bit memory sector beats.
    let launch = (launch_mid, launch_last);
    if !push_memset_aligned(
        out,
        &mut len,
        &mut cur,
        aligned_bytes,
        REMAP_COMPONENTS_16B,
        16,
        MAX_CHUNK_16B_BYTES,
        launch,
        tail_bytes == 0,
    ) || !push_memset_tail(out, &mut len, &mut cur, tail_bytes, launch)
    {
        return None;
    }

    if !push_semaphore_release(out, &mut len, sem_va, seq) {
        return None;
    }
    Some((len, total))
}

/// Encodes a physical `LOCAL_FB` zero-fill with optional Turing+ `DISABLE_PLC` (bit 26)
/// and 16-byte remap (`REMAP_COMPONENTS_16B`), falling back to 8-byte and 1-byte remap for
/// unaligned addresses or tails, followed by a SYS-flushed 1-word semaphore release.
///
/// Matches stock 580.178.04 `channel_utils.c:1069-1166` (`SET_DST_PHYS_MODE = LOCAL_FB`,
/// `LAUNCH_DMA_DST_TYPE_PHYSICAL | REMAP_ENABLE | DISABLE_PLC`).
///
/// Returns `(dwords_written, bytes_covered)`. Caller loops if `bytes > MAX_PUSH_BYTES`.
pub fn encode_phys_memset_zero_push(
    dst_phys: u64,
    bytes: u64,
    sem_va: u64,
    seq: u32,
    disable_plc: bool,
    use_16b: bool,
    out: &mut [u32],
) -> Option<(usize, u64)> {
    if bytes == 0 {
        return Some((0, 0));
    }
    let total = bytes.min(MAX_PUSH_BYTES);
    let end = dst_phys.checked_add(total)?;
    if end > (1u64 << 49) {
        return None;
    }
    let (elem_bytes, remap_components, max_chunk) =
        if use_16b && (dst_phys & 15) == 0 && total >= 16 {
            (16u64, REMAP_COMPONENTS_16B, MAX_CHUNK_16B_BYTES)
        } else if (dst_phys & 7) == 0 && total >= 8 {
            (8u64, REMAP_COMPONENTS_8B, MAX_CHUNK_BYTES)
        } else {
            (0u64, 0u32, MAX_CHUNK_BYTES)
        };
    let aligned_bytes = if elem_bytes != 0 {
        total & !(elem_bytes - 1)
    } else {
        0
    };
    let tail_bytes = total - aligned_bytes;
    let plc_bit = if disable_plc {
        LAUNCH_DMA_DISABLE_PLC
    } else {
        0
    };
    let launch_mid = LAUNCH_DMA_PHYS_MEMSET | plc_bit;
    let launch_last = LAUNCH_DMA_PHYS_MEMSET_FLUSH | plc_bit;

    let mut len = 0usize;
    if !push_word(
        out,
        &mut len,
        method_inc(SUBCH_CE, METHOD_SET_DST_PHYS_MODE, 1),
    ) || !push_word(out, &mut len, PHYS_MODE_LOCAL_FB)
    {
        return None;
    }

    let mut cur = dst_phys;
    let launch = (launch_mid, launch_last);
    if !push_memset_aligned(
        out,
        &mut len,
        &mut cur,
        aligned_bytes,
        remap_components,
        elem_bytes,
        max_chunk,
        launch,
        tail_bytes == 0,
    ) || !push_memset_tail(out, &mut len, &mut cur, tail_bytes, launch)
    {
        return None;
    }

    if !push_semaphore_release(out, &mut len, sem_va, seq) {
        return None;
    }
    Some((len, total))
}

/// Physical `LOCAL_FB` zero-fill used by the GV100 scrubber: 8-byte remap, no `DISABLE_PLC`.
///
/// Returns `(dwords_written, bytes_covered)`. Caller loops if `bytes > MAX_PUSH_BYTES`.
pub fn encode_memset_zero_push(
    dst_phys: u64,
    bytes: u64,
    sem_va: u64,
    seq: u32,
    out: &mut [u32],
) -> Option<(usize, u64)> {
    encode_phys_memset_zero_push(dst_phys, bytes, sem_va, seq, false, false, out)
}

/// Selects the first exposed, non-stubbed asynchronous Copy Engine (`NV2080_ENGINE_TYPE_COPY0..9`,
/// `9..=18`) with a valid dedicated runlist (distinct from `GR0`'s runlist at index `1`, skipping
/// GRCEs just like stock `ceutilsGetFirstAsyncCe_IMPL`). Returns `(nv2080_engine, runlist_id)`.
pub fn select_async_ce_engine(
    runlist: &[u8],
    runlist_valid: &[bool],
    mut exposed: impl FnMut(u32) -> bool,
) -> Option<(u32, u8)> {
    let gr_rl = if runlist_valid.get(1).copied().unwrap_or(false) {
        runlist.get(1).copied()
    } else {
        None
    };
    let mut eng = 9u32;
    while eng <= 18 {
        let idx = eng as usize;
        if exposed(eng) && runlist_valid.get(idx).copied().unwrap_or(false) {
            if let Some(&rl) = runlist.get(idx) {
                if gr_rl != Some(rl) {
                    return Some((eng, rl));
                }
            }
        }
        eng += 1;
    }
    None
}

/// Encodes a physical `LOCAL_FB -> LOCAL_FB` copy (`uvm_hal_volta_ce_memcopy`)
/// followed by a SYS-flushed 1-word semaphore release.
///
/// Returns `(dwords_written, bytes_covered)`.
pub fn encode_memcopy_push(
    dst_phys: u64,
    src_phys: u64,
    bytes: u64,
    sem_va: u64,
    seq: u32,
    out: &mut [u32],
) -> Option<(usize, u64)> {
    if bytes == 0 {
        return Some((0, 0));
    }
    let total = bytes.min(MAX_PUSH_BYTES);
    let mut len = 0usize;
    if !push_word(
        out,
        &mut len,
        method_inc(SUBCH_CE, METHOD_SET_SRC_PHYS_MODE, 2),
    ) || !push_word(out, &mut len, PHYS_MODE_LOCAL_FB)
        || !push_word(out, &mut len, PHYS_MODE_LOCAL_FB)
    {
        return None;
    }

    let mut cur_src = src_phys;
    let mut cur_dst = dst_phys;
    let mut rem = total;
    while rem > 0 {
        let chunk = rem.min(MAX_CHUNK_BYTES);
        let is_last = chunk == rem;
        let launch = if is_last {
            LAUNCH_DMA_PHYS_MEMCOPY_FLUSH
        } else {
            LAUNCH_DMA_PHYS_MEMCOPY
        };
        if !push_word(
            out,
            &mut len,
            method_inc(SUBCH_CE, METHOD_OFFSET_IN_UPPER, 4),
        ) || !push_word(out, &mut len, ((cur_src >> 32) as u32) & 0x1_ffff)
            || !push_word(out, &mut len, cur_src as u32)
            || !push_word(out, &mut len, ((cur_dst >> 32) as u32) & 0x1_ffff)
            || !push_word(out, &mut len, cur_dst as u32)
            || !push_word(
                out,
                &mut len,
                method_inc(SUBCH_CE, METHOD_LINE_LENGTH_IN, 1),
            )
            || !push_word(out, &mut len, chunk as u32)
            || !push_word(out, &mut len, method_inc(SUBCH_CE, METHOD_LAUNCH_DMA, 1))
            || !push_word(out, &mut len, launch)
        {
            return None;
        }
        cur_src = cur_src.wrapping_add(chunk);
        cur_dst = cur_dst.wrapping_add(chunk);
        rem -= chunk;
    }

    if !push_semaphore_release(out, &mut len, sem_va, seq) {
        return None;
    }
    Some((len, total))
}

/// Maximum number of tracked asynchronously-scrubbed VRAM extents.
pub const ASYNC_SCRUB_CAPACITY: usize = 64;

/// Wrap-safe monotonic sequence check: returns `true` iff hardware semaphore `done`
/// has reached or passed `target` (valid for up to `2^31 - 1` in-flight submissions).
#[inline]
pub const fn scrub_seq_reached(done: u32, target: u32) -> bool {
    (done.wrapping_sub(target) as i32) >= 0
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct AsyncScrubExtent {
    pub base: u64,
    pub len: u64,
    /// Hardware 32-bit CE semaphore fence when `pending` is `true`; ignored when `false`.
    pub seq: u32,
    /// `true` while the CE scrub fence `seq` is still in flight; `false` once confirmed scrubbed.
    pub pending: bool,
}

impl AsyncScrubExtent {
    #[inline]
    pub const fn pending_seq(&self) -> Option<u32> {
        if self.pending {
            Some(self.seq)
        } else {
            None
        }
    }
}

/// Outcome of [`AsyncScrubTracker::take_covering`].
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ScrubCoverage {
    /// All bytes in the requested range are already confirmed scrubbed by hardware.
    Completed,
    /// Covered by one or more in-flight scrubs; caller must wait for this 32-bit fence.
    Pending(u32),
}

/// Bounded, sorted, non-overlapping tracker of freed VRAM ranges queued for (or already
/// completed by) the background Copy Engine scrubber.
///
/// Every entry `(base, len, seq, pending)` guarantees that `[base, base + len)` contains
/// zeroed DRAM and cleared CBC metadata once `!pending` (confirmed completed) or once the
/// CE semaphore reaches `seq`. Completed extents are retired out of pending fence
/// comparisons via `retire_completed(done_seq)` so they can never outlive the 32-bit
/// wrapping half-range window. All-zero storage (`vzalloc`/`kzalloc`) is a valid empty
/// tracker, and [`Self::init_in_place`] resets an existing slot without stack temporaries.
pub struct AsyncScrubTracker {
    entries: [AsyncScrubExtent; ASYNC_SCRUB_CAPACITY],
    len: usize,
}

impl AsyncScrubTracker {
    const EMPTY_EXTENT: AsyncScrubExtent = AsyncScrubExtent {
        base: 0,
        len: 0,
        seq: 0,
        pending: false,
    };

    pub const fn new() -> Self {
        Self {
            entries: [Self::EMPTY_EXTENT; ASYNC_SCRUB_CAPACITY],
            len: 0,
        }
    }

    /// Initializes or resets an `AsyncScrubTracker` in place without materializing a large
    /// stack temporary or calling `memset`.
    #[inline(never)]
    pub fn init_in_place(&mut self) {
        let mut i = 0usize;
        while i < ASYNC_SCRUB_CAPACITY {
            self.entries[i] = core::hint::black_box(Self::EMPTY_EXTENT);
            i += 1;
        }
        self.len = 0;
    }

    #[inline]
    pub fn clear(&mut self) {
        self.len = 0;
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    fn delete_at(&mut self, idx: usize) {
        if idx >= self.len {
            return;
        }
        let mut i = idx;
        while i + 1 < self.len {
            self.entries[i] = self.entries[i + 1];
            i += 1;
        }
        self.len -= 1;
    }

    fn insert_at(&mut self, idx: usize, entry: AsyncScrubExtent) {
        if self.len >= ASYNC_SCRUB_CAPACITY || idx > self.len {
            return;
        }
        let mut i = self.len;
        while i > idx {
            self.entries[i] = self.entries[i - 1];
            i -= 1;
        }
        self.entries[idx] = entry;
        self.len += 1;
    }

    /// Marks every pending extent whose fence has been reached by `done_seq` as confirmed
    /// completed (`pending = false`) and coalesces adjacent completed extents.
    ///
    /// Callers must invoke this (directly or via `insert` / `take_covering`) before more
    /// than `2^31 - 1` fences elapse so completed extents never remain in wrapping comparisons.
    #[inline(never)]
    pub fn retire_completed(&mut self, done_seq: u32) {
        let mut i = 0usize;
        while i < self.len {
            if self.entries[i].pending && scrub_seq_reached(done_seq, self.entries[i].seq) {
                self.entries[i].pending = false;
                self.entries[i].seq = 0;
            }
            if i > 0
                && !self.entries[i - 1].pending
                && !self.entries[i].pending
                && self.entries[i - 1]
                    .base
                    .saturating_add(self.entries[i - 1].len)
                    == self.entries[i].base
            {
                let add_len = self.entries[i].len;
                self.entries[i - 1].len = self.entries[i - 1].len.saturating_add(add_len);
                self.delete_at(i);
            } else {
                i += 1;
            }
        }
    }

    fn find_completed_victim(&self, skip_idx: Option<usize>) -> Option<usize> {
        let mut victim: Option<usize> = None;
        let mut min_len = u64::MAX;
        let mut i = 0usize;
        while i < self.len {
            if skip_idx != Some(i) && !self.entries[i].pending && self.entries[i].len <= min_len {
                if victim.is_none() || self.entries[i].len < min_len {
                    min_len = self.entries[i].len;
                    victim = Some(i);
                }
            }
            i += 1;
        }
        victim
    }

    /// Removes `[base, base + len)` from all tracked intervals, splitting or trimming
    /// partially overlapping entries.
    ///
    /// Returns `true` when every remaining pending fragment was preserved, or `false` if a
    /// pending extent had to be split at full capacity with no completed entry to evict.
    #[inline(never)]
    pub fn remove_range(&mut self, base: u64, len: u64) -> bool {
        if len == 0 {
            return true;
        }
        let Some(end) = base.checked_add(len) else {
            self.clear();
            return true;
        };
        let mut all_pending_preserved = true;
        let mut i = 0usize;
        while i < self.len {
            let e = self.entries[i];
            let e_end = e.base.saturating_add(e.len);
            if e_end <= base {
                i += 1;
                continue;
            }
            if e.base >= end {
                break;
            }
            if e.base >= base && e_end <= end {
                self.delete_at(i);
            } else if e.base < base && e_end > end {
                let left = AsyncScrubExtent {
                    base: e.base,
                    len: base - e.base,
                    seq: e.seq,
                    pending: e.pending,
                };
                let right = AsyncScrubExtent {
                    base: end,
                    len: e_end - end,
                    seq: e.seq,
                    pending: e.pending,
                };
                if self.len < ASYNC_SCRUB_CAPACITY {
                    self.entries[i] = left;
                    self.insert_at(i + 1, right);
                    i += 2;
                } else if let Some(victim) = self.find_completed_victim(Some(i)) {
                    self.entries[i] = left;
                    self.delete_at(victim);
                    if victim < i {
                        i -= 1;
                    }
                    self.insert_at(i + 1, right);
                    i += 2;
                } else {
                    if e.pending {
                        all_pending_preserved = false;
                    }
                    // Preserve the larger leftover fragment when at capacity.
                    self.entries[i] = if left.len >= right.len { left } else { right };
                    i += 1;
                }
            } else if e.base < base {
                self.entries[i].len = base - e.base;
                i += 1;
            } else {
                self.entries[i].base = end;
                self.entries[i].len = e_end - end;
                i += 1;
            }
        }
        all_pending_preserved
    }

    /// Records that `[base, base + len)` is scrubbed once the CE semaphore reaches `seq`,
    /// given the latest observed hardware semaphore value `done_seq`.
    ///
    /// Returns `true` when the extent was tracked (or was already completed so dropping it
    /// cannot lose an in-flight fence) without dropping any pending extent. Returns `false`
    /// when the tracker is full of pending extents and cannot record the new pending extent
    /// without evicting another pending extent — callers must then wait synchronously for
    /// `seq` (or retire the channel) so `overlapping_pending_seq` never misses in-flight work.
    #[inline(never)]
    pub fn insert(&mut self, base: u64, len: u64, seq: u32, done_seq: u32) -> bool {
        self.retire_completed(done_seq);
        if len == 0 || base.checked_add(len).is_none() {
            return true;
        }
        let pending = !scrub_seq_reached(done_seq, seq);
        let stored_seq = if pending { seq } else { 0 };
        let preserved = self.remove_range(base, len);
        let end = base + len;
        let mut pos = 0usize;
        while pos < self.len && self.entries[pos].base < base {
            pos += 1;
        }
        let merge_left = pos > 0
            && self.entries[pos - 1]
                .base
                .saturating_add(self.entries[pos - 1].len)
                == base
            && self.entries[pos - 1].pending == pending
            && self.entries[pos - 1].seq == stored_seq;
        let merge_right = pos < self.len
            && end == self.entries[pos].base
            && self.entries[pos].pending == pending
            && self.entries[pos].seq == stored_seq;
        if merge_left && merge_right {
            let right_len = self.entries[pos].len;
            self.entries[pos - 1].len = self.entries[pos - 1]
                .len
                .saturating_add(len)
                .saturating_add(right_len);
            self.delete_at(pos);
            return preserved;
        }
        if merge_left {
            self.entries[pos - 1].len = self.entries[pos - 1].len.saturating_add(len);
            return preserved;
        }
        if merge_right {
            self.entries[pos].base = base;
            self.entries[pos].len = self.entries[pos].len.saturating_add(len);
            return preserved;
        }
        if self.len == ASYNC_SCRUB_CAPACITY {
            let Some(victim) = self.find_completed_victim(None) else {
                // Never evict or silently drop a pending extent; completed extents may be
                // omitted safely since re-scrubbing is only a performance miss.
                return !pending && preserved;
            };
            if !pending && len < self.entries[victim].len {
                return preserved;
            }
            self.delete_at(victim);
            if victim < pos {
                pos -= 1;
            }
        }
        self.insert_at(
            pos,
            AsyncScrubExtent {
                base,
                len,
                seq: stored_seq,
                pending,
            },
        );
        preserved
    }

    /// If `[base, base + len)` is completely covered by tracked scrubbed intervals,
    /// retires any completed fences against `done_seq`, consumes `[base, base + len)`,
    /// and returns either [`ScrubCoverage::Completed`] or the farthest-ahead pending fence.
    #[inline(never)]
    pub fn take_covering(&mut self, base: u64, len: u64, done_seq: u32) -> Option<ScrubCoverage> {
        self.retire_completed(done_seq);
        if len == 0 {
            return None;
        }
        let end = base.checked_add(len)?;
        let mut cur = base;
        let mut max_pending: Option<u32> = None;
        let mut i = 0usize;
        while i < self.len {
            let e = self.entries[i];
            let e_end = e.base.saturating_add(e.len);
            if e_end <= cur {
                i += 1;
                continue;
            }
            if e.base > cur {
                return None;
            }
            if let Some(seq) = e.pending_seq() {
                // Every remaining pending fence is strictly ahead of `done_seq`, so
                // modular distance `seq.wrapping_sub(done_seq)` defines a total order.
                max_pending = Some(match max_pending {
                    None => seq,
                    Some(m) => {
                        if seq.wrapping_sub(done_seq) > m.wrapping_sub(done_seq) {
                            seq
                        } else {
                            m
                        }
                    }
                });
            }
            cur = e_end.min(end);
            if cur == end {
                break;
            }
            i += 1;
        }
        if cur != end {
            return None;
        }
        self.remove_range(base, len);
        Some(match max_pending {
            None => ScrubCoverage::Completed,
            Some(seq) => ScrubCoverage::Pending(seq),
        })
    }

    /// Retires any completed fences against `done_seq` and returns the farthest-ahead pending
    /// fence among all tracked extents that overlap `[base, base + len)`, if any.
    ///
    /// Used on the synchronous scrub fallback path when `[base, base + len)` is only partially
    /// covered so callers wait for (or retire) any in-flight overlapping CE clear before
    /// permitting CPU/BAR1 fallback.
    #[inline(never)]
    pub fn overlapping_pending_seq(&mut self, base: u64, len: u64, done_seq: u32) -> Option<u32> {
        self.retire_completed(done_seq);
        if len == 0 {
            return None;
        }
        let end = base.checked_add(len)?;
        let mut max_pending: Option<u32> = None;
        let mut i = 0usize;
        while i < self.len {
            let e = self.entries[i];
            let e_end = e.base.saturating_add(e.len);
            if e_end <= base {
                i += 1;
                continue;
            }
            if e.base >= end {
                break;
            }
            if let Some(seq) = e.pending_seq() {
                max_pending = Some(match max_pending {
                    None => seq,
                    Some(m) => {
                        if seq.wrapping_sub(done_seq) > m.wrapping_sub(done_seq) {
                            seq
                        } else {
                            m
                        }
                    }
                });
            }
            i += 1;
        }
        max_pending
    }
}

impl Default for AsyncScrubTracker {
    fn default() -> Self {
        Self::new()
    }
}

/// Hardware register offsets used by GV100 Scrub-CE RC recovery (`#1069`, `#994`).
pub const REG_PMC_INTR_0: u64 = 0x100;
pub const REG_PMC_ENABLE: u64 = 0x200;
pub const REG_PFIFO_INTR_0: u64 = 0x2100;
pub const REG_PFIFO_ENG_RUNLIST_BASE: u64 = 0x2284;
pub const REG_PFIFO_INTR_MMU_FAULT_ID: u64 = 0x259c;
pub const REG_PFIFO_FB_IFACE_CLEAR: u64 = 0x262c;
pub const REG_PFIFO_SCHED_DISABLE: u64 = 0x2630;
pub const REG_PFIFO_PREEMPT: u64 = 0x2634;
pub const REG_PFIFO_RUNLIST_EVENT: u64 = 0x2a00;
pub const REG_PFIFO_ENG_FAULT_BASE: u64 = 0x2a30;
pub const REG_PBDMA_INTR_0_BASE: u64 = 0x4_0108;
pub const REG_PBDMA_INTR_1_BASE: u64 = 0x4_0148;
pub const PBDMA_STRIDE: u64 = 0x2000;
pub const PBDMA_COUNT: u64 = 14;
pub const REG_MMU_CTRL: u64 = 0x10_0c80;
pub const REG_MMU_INVALIDATE_PDB: u64 = 0x10_0cb8;
pub const REG_MMU_INVALIDATE: u64 = 0x10_0cbc;
pub const REG_MMU_INVALIDATE_UPPER: u64 = 0x10_0cec;
pub const REG_MMU_FAULT_STATUS: u64 = 0x10_0e60;

/// Diagnostic fail codes matching `NOTE_SCRUB_CE` (`0x5343_0001`).
pub const FAIL_TSG_PREEMPT: u32 = 0xdead_0002;
pub const FAIL_RUNLIST_PENDING: u32 = 0xdead_0003;
pub const FAIL_CCSR_BUSY: u32 = 0xdead_0004;
pub const FAIL_UNBIND: u32 = 0xdead_0005;
/// Diagnostic note value indicating bounded CE/PFIFO/MMU RC recovery succeeded.
pub const NOTE_RC_RECOVERED: u32 = 0x5243_0001;

/// Hardware abstraction for GV100 Scrub-CE retirement and bounded RC recovery.
pub trait ScrubCeHw {
    fn rd32(&self, offset: u64) -> u32;
    fn wr32(&mut self, offset: u64, value: u32);
    /// Checked register write; returns `false` if the underlying MMIO/PCI write failed.
    fn wr32_checked(&mut self, offset: u64, value: u32) -> bool {
        self.wr32(offset, value);
        true
    }
    fn busy_us(&mut self, us: u32);
    fn flush_bus(&mut self) -> bool;
    fn disable_channel(&mut self);
    fn preempt_tsg(&mut self) -> bool;
    fn submit_and_flush_runlist(&mut self) -> bool;
    fn channel_busy_or_loaded(&mut self) -> bool;
    fn unbind_channel(&mut self) -> bool;
    /// Optional persistent per-runlist `(pending_mask, orig_disabled_mask)` storage for
    /// `NV_PFIFO_SCHED_DISABLE` bits across retries when scheduling restoration fails.
    fn pending_sched_restore_masks_mut(&mut self) -> Option<(&mut u32, &mut u32)> {
        None
    }
    /// Returns `true` when another subsystem (e.g., dirty CE topology on async CE runlists
    /// 6..=12, or HBM reclocking that itself added `runlist` to `NV_PFIFO_SCHED_DISABLE`)
    /// already owns restoring `runlist`, so RC recovery may hand off its hold without
    /// re-enabling the runlist in hardware.
    fn keep_sched_disabled(&self, _runlist: u32) -> bool {
        false
    }
    /// Returns `true` when `runlist` must stay disabled for now (e.g., HBM clock is still
    /// unverified) even though the other subsystem does NOT own restoring `runlist`, so RC
    /// recovery must defer clearing the bit in hardware while RETAINING its pending restore
    /// obligation until the guard clears.
    fn defer_sched_enable(&self, _runlist: u32) -> bool {
        false
    }
    /// Returns `true` when `runlist`'s current hardware `NV_PFIFO_SCHED_DISABLE` bit is a
    /// temporary HBM-owned pause (rather than a genuinely pre-disabled runlist), so RC
    /// captures `orig_disabled = false` instead of treating HBM's pause as the original state.
    fn hbm_owns_sched_disable(&self, _runlist: u32) -> bool {
        false
    }
}

#[inline]
const fn is_invalid_pri_word(v: u32) -> bool {
    v == u32::MAX || (v >> 20) == 0xbad
}

fn restore_or_release_sched_bit<H: ScrubCeHw>(
    hw: &mut H,
    runlist: u32,
    orig_disabled: bool,
) -> bool {
    let rl_bit = 1u32 << (runlist & 31);
    let cur_sched = hw.rd32(REG_PFIFO_SCHED_DISABLE);
    if is_invalid_pri_word(cur_sched) {
        return false;
    }
    let restored = if hw.keep_sched_disabled(runlist) {
        (cur_sched & rl_bit) != 0
    } else if !orig_disabled && hw.defer_sched_enable(runlist) {
        return false;
    } else {
        let want_sched = if orig_disabled {
            cur_sched | rl_bit
        } else {
            cur_sched & !rl_bit
        };
        if hw.wr32_checked(REG_PFIFO_SCHED_DISABLE, want_sched) {
            let after_sched = hw.rd32(REG_PFIFO_SCHED_DISABLE);
            !is_invalid_pri_word(after_sched) && ((after_sched & rl_bit) != 0) == orig_disabled
        } else {
            false
        }
    };
    if restored {
        if let Some((pending_mask, orig_mask)) = hw.pending_sched_restore_masks_mut() {
            *pending_mask &= !rl_bit;
            *orig_mask &= !rl_bit;
        }
    }
    restored
}

/// Result of [`stop_scrub_ce_with_rc`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StopOutcome {
    /// `true` iff the scrub channel is cleanly retired and unbound (`retire_pending` can clear).
    pub retired: bool,
    /// `true` if bounded CE/PFIFO/MMU RC recovery ran to clear a wedged preempt/runlist/CCSR.
    pub rc_recovered: bool,
    /// Non-zero `0xdead_000x` diagnostic code when `retired == false`.
    pub fail_code: u32,
}

fn poll_bit_clear<H: ScrubCeHw>(hw: &mut H, reg: u64, mask: u32, iters: u32) -> bool {
    if (hw.rd32(reg) & mask) == 0 {
        return true;
    }
    for _ in 0..iters {
        let v = hw.rd32(reg);
        if v == u32::MAX {
            return false;
        }
        if (v & mask) == 0 {
            return true;
        }
        hw.busy_us(1);
    }
    false
}

/// W1C-clears pending PBDMA (`0x40108`/`0x40148`), PFIFO (`0x2100`/`0x2a00`), and non-replayable
/// HUB MMU fault (`0x100e60`/`0x259c`) status bits.
pub fn clear_pfifo_pbdma_mmu_intrs<H: ScrubCeHw>(hw: &mut H) {
    for p in 0..PBDMA_COUNT {
        let i0 = hw.rd32(REG_PBDMA_INTR_0_BASE + p * PBDMA_STRIDE);
        if i0 == u32::MAX {
            return;
        }
        if i0 != 0 {
            hw.wr32(REG_PBDMA_INTR_0_BASE + p * PBDMA_STRIDE, i0);
        }
        let i1 = hw.rd32(REG_PBDMA_INTR_1_BASE + p * PBDMA_STRIDE);
        if i1 == u32::MAX {
            return;
        }
        if i1 != 0 {
            hw.wr32(REG_PBDMA_INTR_1_BASE + p * PBDMA_STRIDE, i1);
        }
    }
    let intr = hw.rd32(REG_PFIFO_INTR_0);
    if intr == u32::MAX {
        return;
    }
    if intr != 0 {
        hw.wr32(REG_PFIFO_INTR_0, intr);
    }
    let rl_evt = hw.rd32(REG_PFIFO_RUNLIST_EVENT);
    if rl_evt != 0 && rl_evt != u32::MAX {
        hw.wr32(REG_PFIFO_RUNLIST_EVENT, rl_evt);
    }
    let fstat = hw.rd32(REG_MMU_FAULT_STATUS);
    if fstat != 0 && fstat != u32::MAX {
        hw.wr32(REG_MMU_FAULT_STATUS, 0x8000_0000);
    }
    let fid = hw.rd32(REG_PFIFO_INTR_MMU_FAULT_ID);
    if fid != 0 && fid != u32::MAX {
        hw.wr32(REG_PFIFO_INTR_MMU_FAULT_ID, fid);
    }
}

/// Bounded GV100 CE / PFIFO / MMU RC recovery sequence (`#1069`, `#994`):
/// cancels stalled replayable MMU faults, disables scheduling on `runlist`, clears PBDMA/PFIFO/MMU
/// faults, pulses `pmc_ce_mask` in `NV_PMC_ENABLE` (`0x200`), invalidates TLB + un-cancels
/// replayable faults, re-enables scheduling, flushes bus, and verifies `TSG_PREEMPT` (`0x2634`
/// bit 20) and `NV_PFIFO_ENG_RUNLIST(runlist)` bit 20 are clear.
pub fn reset_ce_and_clear_faults<H: ScrubCeHw>(
    hw: &mut H,
    runlist: u32,
    pmc_ce_mask: u32,
    poll_iters: u32,
) -> bool {
    let pmc = hw.rd32(REG_PMC_ENABLE);
    if is_invalid_pri_word(pmc) {
        return false;
    }
    let rl_bit = 1u32 << (runlist & 31);
    let sched = hw.rd32(REG_PFIFO_SCHED_DISABLE);
    if is_invalid_pri_word(sched) {
        return false;
    }
    let hbm_owned = hw.hbm_owns_sched_disable(runlist);
    let orig_disabled =
        if let Some((pending_mask, orig_mask)) = hw.pending_sched_restore_masks_mut() {
            if (*pending_mask & rl_bit) != 0 {
                (*orig_mask & rl_bit) != 0
            } else {
                let disabled = (sched & rl_bit) != 0 && !hbm_owned;
                *pending_mask |= rl_bit;
                if disabled {
                    *orig_mask |= rl_bit;
                } else {
                    *orig_mask &= !rl_bit;
                }
                disabled
            }
        } else {
            (sched & rl_bit) != 0 && !hbm_owned
        };
    if !hw.wr32_checked(REG_PFIFO_SCHED_DISABLE, sched | rl_bit) {
        return false;
    }
    let disabled_sched = hw.rd32(REG_PFIFO_SCHED_DISABLE);
    if is_invalid_pri_word(disabled_sched) || (disabled_sched & rl_bit) == 0 {
        return false;
    }

    // 1. If a replayable MMU fault (NV_PMC_INTR_0 bit 9) is pending, cancel globally so
    //    stalled CE/PBDMA/PFIFO pipelines can drain.
    let pmc0 = hw.rd32(REG_PMC_INTR_0);
    if pmc0 != u32::MAX && (pmc0 & 0x200) != 0 {
        for _ in 0..poll_iters.min(10_000) {
            let v = hw.rd32(REG_MMU_CTRL);
            if v == u32::MAX || (v & 0x00ff_0000) != 0 {
                break;
            }
            hw.busy_us(1);
        }
        hw.wr32(REG_MMU_INVALIDATE_PDB, 0);
        hw.wr32(REG_MMU_INVALIDATE_UPPER, 0);
        // TRIGGER | ALL_VA | ALL_PDB | REPLAY_CANCEL_GLOBAL (4<<3) | SYS_MEMBAR | ACK_GLOBALLY
        hw.wr32(REG_MMU_INVALIDATE, 0x8000_00e3);
        for _ in 0..poll_iters.min(10_000) {
            let v = hw.rd32(REG_MMU_CTRL);
            if v == u32::MAX || (v & 0x8000) != 0 {
                break;
            }
            hw.busy_us(1);
        }
    }

    // 2. Clear PBDMA, PFIFO, engine fault, and HUB MMU fault latches.
    clear_pfifo_pbdma_mmu_intrs(hw);
    let eng_reg = REG_PFIFO_ENG_FAULT_BASE + u64::from(runlist & 31) * 4;
    hw.wr32(eng_reg, 0);
    hw.wr32(REG_PFIFO_FB_IFACE_CLEAR, rl_bit);

    // 3. Reset CE engine(s) via NV_PMC_ENABLE (0x200) + verified readback barriers.
    let ce_reset_ok = if pmc_ce_mask != 0 {
        hw.wr32(REG_PMC_ENABLE, pmc & !pmc_ce_mask);
        let disabled = hw.rd32(REG_PMC_ENABLE);
        let disable_ok = disabled != u32::MAX && (disabled & pmc_ce_mask) == 0;
        hw.busy_us(20);
        hw.wr32(REG_PMC_ENABLE, pmc | pmc_ce_mask);
        let enabled = hw.rd32(REG_PMC_ENABLE);
        let enable_ok = enabled != u32::MAX && (enabled & pmc_ce_mask) == pmc_ce_mask;
        hw.busy_us(20);
        disable_ok && enable_ok
    } else {
        true
    };

    // 4. Global TLB invalidate + REPLAY_START_ACK_ALL so replayable faults resume cleanly.
    //    Require checked submission before polling so a failed PCI write never mistakes an
    //    already-idle trigger bit for a completed MMU command; still restore scheduling below.
    let mmu_pdb_ok =
        hw.wr32_checked(REG_MMU_INVALIDATE_PDB, 0) && hw.wr32_checked(REG_MMU_INVALIDATE_UPPER, 0);
    let mmu_inv_ok = mmu_pdb_ok
        && hw.wr32_checked(REG_MMU_INVALIDATE, 0x8000_00d3)
        && poll_bit_clear(hw, REG_MMU_INVALIDATE, 0x8000_0000, poll_iters.min(10_000));
    let mmu_replay_ok = mmu_pdb_ok
        && hw.wr32_checked(REG_MMU_INVALIDATE, 0x8000_00c3)
        && poll_bit_clear(hw, REG_MMU_INVALIDATE, 0x8000_0000, poll_iters.min(10_000));

    // 5. Clear any fault bits raised during reset, restore `rl_bit` in `REG_PFIFO_SCHED_DISABLE`
    //    to its entry state in `sched` (unless dirty topology owns keeping it disabled) while
    //    preserving every other bit's current value, and flush bus.
    clear_pfifo_pbdma_mmu_intrs(hw);
    hw.wr32(eng_reg, 0);
    hw.wr32(REG_PFIFO_FB_IFACE_CLEAR, rl_bit);
    let sched_restored = restore_or_release_sched_bit(hw, runlist, orig_disabled);
    let bus_ok = hw.flush_bus();

    let eng_rl_reg = REG_PFIFO_ENG_RUNLIST_BASE + 8 * u64::from(runlist & 31);
    ce_reset_ok
        && mmu_inv_ok
        && mmu_replay_ok
        && sched_restored
        && bus_ok
        && poll_bit_clear(hw, REG_PFIFO_PREEMPT, 1 << 20, poll_iters)
        && poll_bit_clear(hw, eng_rl_reg, 1 << 20, poll_iters)
}

/// Stops, preempts, removes from runlist, and unbinds the GV100 internal scrub CE channel
/// (`_nv028267rm` sequence), with bounded CE/PFIFO/MMU RC recovery on `TSG_PREEMPT` (`0x2634`
/// bit 20), `NV_PFIFO_ENG_RUNLIST(runlist)` bit 20, or CCSR busy timeout (`#1069`, `#994`).
pub fn stop_scrub_ce_with_rc<H: ScrubCeHw>(
    hw: &mut H,
    runlist: u32,
    pmc_ce_mask: u32,
    poll_iters: u32,
) -> StopOutcome {
    hw.disable_channel();
    let mut rc_recovered = false;

    // 1. Wait or issue TSG_PREEMPT (0x2634 bit 20). On timeout, run bounded CE/FIFO RC recovery.
    let preempt_ok = if (hw.rd32(REG_PFIFO_PREEMPT) & (1 << 20)) != 0 {
        poll_bit_clear(hw, REG_PFIFO_PREEMPT, 1 << 20, poll_iters)
    } else {
        hw.preempt_tsg() && (hw.rd32(REG_PFIFO_PREEMPT) & (1 << 20)) == 0
    };
    if !preempt_ok {
        if !reset_ce_and_clear_faults(hw, runlist, pmc_ce_mask, poll_iters) {
            hw.flush_bus();
            return StopOutcome {
                retired: false,
                rc_recovered: false,
                fail_code: FAIL_TSG_PREEMPT,
            };
        }
        rc_recovered = true;
    }

    // 2. Ensure ENG_RUNLIST(runlist) PENDING bit 20 is clear before submitting updated runlist.
    let eng_rl_reg = REG_PFIFO_ENG_RUNLIST_BASE + 8 * u64::from(runlist & 31);
    if !poll_bit_clear(hw, eng_rl_reg, 1 << 20, poll_iters) {
        if rc_recovered || !reset_ce_and_clear_faults(hw, runlist, pmc_ce_mask, poll_iters) {
            hw.flush_bus();
            return StopOutcome {
                retired: false,
                rc_recovered,
                fail_code: FAIL_RUNLIST_PENDING,
            };
        }
        rc_recovered = true;
    }

    // 3. Submit updated runlist excluding the scrub channel and wait for PENDING bit 20 clear.
    if !hw.submit_and_flush_runlist() || !poll_bit_clear(hw, eng_rl_reg, 1 << 20, poll_iters) {
        if rc_recovered
            || !reset_ce_and_clear_faults(hw, runlist, pmc_ce_mask, poll_iters)
            || !hw.submit_and_flush_runlist()
            || !poll_bit_clear(hw, eng_rl_reg, 1 << 20, poll_iters)
        {
            hw.flush_bus();
            return StopOutcome {
                retired: false,
                rc_recovered,
                fail_code: FAIL_RUNLIST_PENDING,
            };
        }
        rc_recovered = true;
    }

    // 4. Verify CCSR BUSY and PBDMA/engine loaded bits clear before unbind.
    let mut idle = false;
    for _ in 0..poll_iters {
        if !hw.channel_busy_or_loaded() {
            idle = true;
            break;
        }
        hw.busy_us(1);
    }
    if !idle {
        if !rc_recovered
            && reset_ce_and_clear_faults(hw, runlist, pmc_ce_mask, poll_iters)
            && hw.submit_and_flush_runlist()
            && poll_bit_clear(hw, eng_rl_reg, 1 << 20, poll_iters)
        {
            rc_recovered = true;
            for _ in 0..poll_iters {
                if !hw.channel_busy_or_loaded() {
                    idle = true;
                    break;
                }
                hw.busy_us(1);
            }
        }
        if !idle {
            hw.flush_bus();
            return StopOutcome {
                retired: false,
                rc_recovered,
                fail_code: FAIL_CCSR_BUSY,
            };
        }
    }

    if !hw.unbind_channel() || !hw.flush_bus() {
        return StopOutcome {
            retired: false,
            rc_recovered,
            fail_code: FAIL_UNBIND,
        };
    }
    // If an earlier recovery left scheduling restoration pending for `runlist`,
    // confirm restoration of the original bit before reporting clean retirement.
    let rl_bit = 1u32 << (runlist & 31);
    let pending_orig =
        hw.pending_sched_restore_masks_mut()
            .and_then(|(pending_mask, orig_mask)| {
                if (*pending_mask & rl_bit) != 0 {
                    Some((*orig_mask & rl_bit) != 0)
                } else {
                    None
                }
            });
    if let Some(orig_disabled) = pending_orig {
        if !restore_or_release_sched_bit(hw, runlist, orig_disabled) {
            return StopOutcome {
                retired: false,
                rc_recovered,
                fail_code: FAIL_RUNLIST_PENDING,
            };
        }
    }
    StopOutcome {
        retired: true,
        rc_recovered,
        fail_code: 0,
    }
}

#[cfg(test)]
mod tests {
    extern crate std;
    use super::*;

    #[test]
    fn exact_clc3b5_constants_and_headers() {
        // NVB06F_DMA_SEC_OP_INC_METHOD (1<<29) | count=1 (1<<16) | subch=4 (4<<13) | addr=0
        assert_eq!(method_inc(SUBCH_CE, METHOD_SET_OBJECT, 1), 0x2001_8000);
        // SET_REMAP_CONST_A (0x700 >> 2 = 0x1c0), count=3, subch=4
        assert_eq!(
            method_inc(SUBCH_CE, METHOD_SET_REMAP_CONST_A, 3),
            0x2003_81c0
        );
        // SET_SEMAPHORE_A (0x240 >> 2 = 0x90), count=3, subch=4
        assert_eq!(method_inc(SUBCH_CE, METHOD_SET_SEMAPHORE_A, 3), 0x2003_8090);
        // Exact clc3b5.h / uvm_volta_ce.c bitmasks:
        assert_eq!(REMAP_COMPONENTS_8B, 0x0103_0054);
        assert_eq!(REMAP_COMPONENTS_1B, 0x0000_0005);
        assert_eq!(LAUNCH_DMA_PHYS_MEMSET, 0x0000_2582);
        assert_eq!(LAUNCH_DMA_PHYS_MEMSET_FLUSH, 0x0000_2586);
        assert_eq!(LAUNCH_DMA_PHYS_MEMCOPY, 0x0000_3182);
        assert_eq!(LAUNCH_DMA_PHYS_MEMCOPY_FLUSH, 0x0000_3186);
        assert_eq!(LAUNCH_DMA_SEMAPHORE_RELEASE_SYS, 0x0000_000c);
    }

    #[test]
    fn init_and_gpfifo_encoding() {
        let mut buf = [0u32; 32];
        let n = encode_init_push(0x1_0000_2000, 1, &mut buf).unwrap();
        assert_eq!(n, 8);
        assert_eq!(buf[0], 0x2001_8000); // SET_OBJECT subch 4
        assert_eq!(buf[1], 0x0000_c3b5);
        assert_eq!(buf[2], 0x2003_8090); // SET_SEMAPHORE_A..PAYLOAD
        assert_eq!(buf[3], 0x0000_0001);
        assert_eq!(buf[4], 0x0000_2000);
        assert_eq!(buf[5], 0x0000_0001);
        assert_eq!(buf[6], 0x2001_80c0); // LAUNCH_DMA (0x300 >> 2 = 0xc0)
        assert_eq!(buf[7], 0x0000_000c);

        // NVC36F_GP_ENTRY: VA 0x1_0000_1000, PRIV=1 (0x100), LENGTH=8 (8<<10 = 0x2000)
        assert_eq!(
            encode_gpfifo_entry(0x1_0000_1000, n as u32),
            [0x0000_1000, 0x0000_2101]
        );
    }

    #[test]
    fn memset_zero_2mib_and_multi_gib_exact() {
        let mut buf = [0u32; MAX_PUSH_DWORDS];
        // 2 MiB at 0x1_2000_0000 -> 262,144 (0x4_0000) 8-byte elements
        let (n, covered) = encode_phys_memset_zero_push(
            0x1_2000_0000,
            0x20_0000,
            0x1_0000_2000,
            7,
            false,
            false,
            &mut buf,
        )
        .unwrap();
        assert_eq!(covered, 0x20_0000);
        assert_eq!(n, 19);
        // SET_DST_PHYS_MODE = LOCAL_FB (0)
        assert_eq!(buf[0], method_inc(SUBCH_CE, METHOD_SET_DST_PHYS_MODE, 1));
        assert_eq!(buf[1], 0);
        // SET_REMAP_CONST_A/B/COMPONENTS
        assert_eq!(buf[2], method_inc(SUBCH_CE, METHOD_SET_REMAP_CONST_A, 3));
        assert_eq!(buf[3], 0);
        assert_eq!(buf[4], 0);
        assert_eq!(buf[5], 0x0103_0054);
        // OFFSET_OUT_UPPER/LOWER
        assert_eq!(buf[6], method_inc(SUBCH_CE, METHOD_OFFSET_OUT_UPPER, 2));
        assert_eq!(buf[7], 0x0000_0001);
        assert_eq!(buf[8], 0x2000_0000);
        // LINE_LENGTH_IN = 2 MiB / 8
        assert_eq!(buf[9], method_inc(SUBCH_CE, METHOD_LINE_LENGTH_IN, 1));
        assert_eq!(buf[10], 0x0004_0000);
        // LAUNCH_DMA with SYS flush
        assert_eq!(buf[11], method_inc(SUBCH_CE, METHOD_LAUNCH_DMA, 1));
        assert_eq!(buf[12], 0x0000_2586);
        // Semaphore release seq=7
        assert_eq!(buf[16], 7);
        assert_eq!(buf[18], 0x0000_000c);

        // 640 MiB splits into 3 chunks (256 MiB + 256 MiB + 128 MiB), only last flushes.
        let (n2, cov2) = encode_phys_memset_zero_push(
            0x2000_0000,
            0x2800_0000,
            0x1_0000_2000,
            8,
            false,
            false,
            &mut buf,
        )
        .unwrap();
        assert_eq!(cov2, 0x2800_0000);
        assert!(n2 < MAX_PUSH_DWORDS);
        // First chunk LAUNCH_DMA has no flush, third has SYS flush:
        assert_eq!(buf[12], LAUNCH_DMA_PHYS_MEMSET);
        assert_eq!(buf[12 + 7], LAUNCH_DMA_PHYS_MEMSET);
        assert_eq!(buf[12 + 14], LAUNCH_DMA_PHYS_MEMSET_FLUSH);
    }

    #[test]
    fn memcopy_golden_ctx_1_5mib_exact() {
        let mut buf = [0u32; MAX_PUSH_DWORDS];
        let (n, covered) = encode_memcopy_push(
            0x3_f000_0000,
            0x3_e000_0000,
            0x18_0000,
            0x1_0000_2000,
            42,
            &mut buf,
        )
        .unwrap();
        assert_eq!(covered, 0x18_0000);
        assert_eq!(n, 18);
        assert_eq!(buf[0], method_inc(SUBCH_CE, METHOD_SET_SRC_PHYS_MODE, 2));
        assert_eq!(buf[1], 0);
        assert_eq!(buf[2], 0);
        assert_eq!(buf[3], method_inc(SUBCH_CE, METHOD_OFFSET_IN_UPPER, 4));
        assert_eq!(buf[4], 3);
        assert_eq!(buf[5], 0xe000_0000);
        assert_eq!(buf[6], 3);
        assert_eq!(buf[7], 0xf000_0000);
        assert_eq!(buf[9], 0x18_0000);
        assert_eq!(buf[11], LAUNCH_DMA_PHYS_MEMCOPY_FLUSH);
        assert_eq!(buf[15], 42);
        assert_eq!(buf[17], LAUNCH_DMA_SEMAPHORE_RELEASE_SYS);
    }

    #[test]
    fn ampere_virtual_memset_sets_disable_plc_and_virtual_dst() {
        let mut buf = [0u32; MAX_PUSH_DWORDS];
        let n_init = encode_init_push_class(0xc7b5, 0x0010_6000, 1, &mut buf).unwrap();
        assert_eq!(n_init, 8);
        assert_eq!(buf[1], 0xc7b5);
        assert_eq!(
            encode_gpfifo_entry_user(0x0010_2000, n_init as u32),
            [0x0010_2000, 0x0000_2000]
        );

        let (n, covered) = encode_virtual_memset_zero_push(
            0x2_0000_0000,
            0x4000_0000, // 1 GiB -> 2 chunks of 512 MiB (16B remap)
            0x0010_6000,
            9,
            true,
            &mut buf,
        )
        .unwrap();
        assert_eq!(covered, 0x4000_0000);
        assert_eq!(n, 24);
        // No SET_DST_PHYS_MODE; starts directly with SET_REMAP_CONST_A/B/COMPONENTS:
        assert_eq!(buf[0], method_inc(SUBCH_CE, METHOD_SET_REMAP_CONST_A, 3));
        assert_eq!(buf[3], REMAP_COMPONENTS_16B);
        // First chunk (512 MiB): DST_TYPE_VIRTUAL (bit 13 = 0) + DISABLE_PLC (bit 26 = 1), no flush
        assert_eq!(buf[10], LAUNCH_DMA_VIRT_MEMSET | LAUNCH_DMA_DISABLE_PLC);
        assert_eq!(buf[10] & LAUNCH_DMA_DST_PHYSICAL, 0);
        assert_ne!(buf[10] & LAUNCH_DMA_DISABLE_PLC, 0);
        // Second chunk (512 MiB): DST_TYPE_VIRTUAL + DISABLE_PLC + SYS flush
        assert_eq!(
            buf[17],
            LAUNCH_DMA_VIRT_MEMSET_FLUSH | LAUNCH_DMA_DISABLE_PLC
        );
        // Trailing semaphore release payload == 9
        assert_eq!(buf[21], 9);
        assert_eq!(buf[23], LAUNCH_DMA_SEMAPHORE_RELEASE_SYS);

        // Exact 49-bit boundary end is valid.
        let exact_va = (1u64 << 49) - 0x2000_0000;
        assert!(encode_virtual_memset_zero_push(
            exact_va,
            0x2000_0000,
            0x10_6000,
            10,
            true,
            &mut buf
        )
        .is_some());
        // Crossing 2^49 or overflowing u64 must return None before writing any words.
        let mut untouched = [0xdead_beefu32; MAX_PUSH_DWORDS];
        assert_eq!(
            encode_virtual_memset_zero_push(
                exact_va,
                0x2000_0010,
                0x10_6000,
                11,
                true,
                &mut untouched,
            ),
            None
        );
        assert!(untouched.iter().all(|&w| w == 0xdead_beef));
        assert_eq!(
            encode_virtual_memset_zero_push(u64::MAX - 8, 16, 0x10_6000, 12, true, &mut untouched),
            None
        );
        assert!(untouched.iter().all(|&w| w == 0xdead_beef));
    }

    #[test]
    fn async_scrub_tracker_covers_splits_coalesces_and_wraps() {
        let mut t = AsyncScrubTracker::new();
        t.insert(0x0010_0000, 0x1000, 1, 0);
        t.init_in_place();
        assert!(t.is_empty());

        t.insert(0x1000_0000, 0x0ac0_0000, 10, 0);
        t.insert(0x1ac0_0000, 0x0540_0000, 11, 0);
        // Combined range covered across two entries -> returns max pending seq (11).
        assert_eq!(
            t.take_covering(0x1000_0000, 0x1000_0000, 0),
            Some(ScrubCoverage::Pending(11))
        );
        assert!(t.is_empty());

        // Partial sub-range consumes middle and preserves both sides.
        t.insert(0x2000_0000, 0x0040_0000, 20, 0);
        assert_eq!(
            t.take_covering(0x2010_0000, 0x0010_0000, 0),
            Some(ScrubCoverage::Pending(20))
        );
        assert_eq!(t.len(), 2);
        // Gap in the middle must fail coverage.
        assert_eq!(t.take_covering(0x2000_0000, 0x0040_0000, 0), None);
        assert_eq!(
            t.take_covering(0x2000_0000, 0x0010_0000, 20),
            Some(ScrubCoverage::Completed)
        );
        assert_eq!(
            t.take_covering(0x2020_0000, 0x0020_0000, 20),
            Some(ScrubCoverage::Completed)
        );
        assert!(t.is_empty());

        // Same-seq adjacent ranges coalesce.
        t.insert(0x3000_0000, 0x10_0000, 30, 0);
        t.insert(0x3010_0000, 0x10_0000, 30, 0);
        assert_eq!(t.len(), 1);
        assert_eq!(
            t.take_covering(0x3000_0000, 0x20_0000, 0),
            Some(ScrubCoverage::Pending(30))
        );

        // Completed extent from seq=0 must be retired and never beat a live pending
        // fence at 0x8000_0000 when done=0x7fff_ffff.
        t.insert(0x4000_0000, 0x10_0000, 0, u32::MAX);
        t.insert(0x4010_0000, 0x10_0000, 0x8000_0000, 0x7fff_ffff);
        assert_eq!(
            t.take_covering(0x4000_0000, 0x20_0000, 0x7fff_ffff),
            Some(ScrubCoverage::Pending(0x8000_0000))
        );
        t.insert(0x5000_0000, 0x10_0000, 0, u32::MAX);
        t.insert(0x5010_0000, 0x10_0000, 0x8000_0000, 0x7fff_ffff);
        assert_eq!(
            t.take_covering(0x5000_0000, 0x20_0000, 0x8000_0000),
            Some(ScrubCoverage::Completed)
        );

        // Wrap-safe sequence comparison across u32::MAX -> 0.
        assert!(scrub_seq_reached(0, u32::MAX));
        assert!(scrub_seq_reached(5, u32::MAX - 2));
        assert!(!scrub_seq_reached(u32::MAX - 2, 5));
    }

    #[test]
    fn async_scrub_tracker_full_never_drops_or_evicts_pending_extents() {
        let mut t = AsyncScrubTracker::new();
        // Fill all 64 slots with disjoint pending extents.
        for i in 0..ASYNC_SCRUB_CAPACITY {
            let base = ((i as u64) + 1) * 0x10_0000;
            let seq = (i as u32) + 1;
            assert!(t.insert(base, 0x4_0000, seq, 0));
        }
        assert_eq!(t.len(), ASYNC_SCRUB_CAPACITY);

        // 65th pending extent (even if much larger than existing ones) must fail insert
        // rather than evicting an existing pending extent or silently dropping itself.
        let extra_base = ((ASYNC_SCRUB_CAPACITY as u64) + 2) * 0x10_0000;
        assert!(!t.insert(extra_base, 0x100_0000, 100, 0));
        assert_eq!(t.len(), ASYNC_SCRUB_CAPACITY);
        for i in 0..ASYNC_SCRUB_CAPACITY {
            let base = ((i as u64) + 1) * 0x10_0000;
            assert_eq!(
                t.overlapping_pending_seq(base, 0x4_0000, 0),
                Some((i as u32) + 1)
            );
        }

        // Splitting a pending extent in the middle when all 64 slots are pending must
        // report `false` so callers know a pending fragment could not be kept.
        assert!(!t.remove_range(0x11_0000, 0x1_0000));

        // Once fence 1 completes (`done_seq = 1`), slot 0 is retired and may be evicted to
        // track a new (even smaller) pending extent.
        assert!(t.insert(extra_base, 0x1000, 100, 1));
        assert_eq!(t.len(), ASYNC_SCRUB_CAPACITY);
        assert_eq!(t.overlapping_pending_seq(extra_base, 0x1000, 1), Some(100));
    }

    #[test]
    fn phys_memset_turing_plus_16b_and_disable_plc() {
        let mut buf = [0u32; MAX_PUSH_DWORDS];
        // 1 GiB at 0x2_0000_0000 -> 2 chunks of 512 MiB with 16-byte remap + DISABLE_PLC.
        let (n, covered) = encode_phys_memset_zero_push(
            0x2_0000_0000,
            0x4000_0000,
            0x2_0000_2000,
            13,
            true,
            true,
            &mut buf,
        )
        .unwrap();
        assert_eq!(covered, 0x4000_0000);
        assert_eq!(n, 26);
        assert_eq!(buf[0], method_inc(SUBCH_CE, METHOD_SET_DST_PHYS_MODE, 1));
        assert_eq!(buf[1], PHYS_MODE_LOCAL_FB);
        assert_eq!(buf[2], method_inc(SUBCH_CE, METHOD_SET_REMAP_CONST_A, 3));
        assert_eq!(buf[5], REMAP_COMPONENTS_16B);
        // Chunk 0 (512 MiB = 0x0200_0000 * 16B): DST_PHYSICAL + REMAP + DISABLE_PLC, no flush
        assert_eq!(buf[10], 0x0200_0000);
        assert_eq!(buf[12], LAUNCH_DMA_PHYS_MEMSET | LAUNCH_DMA_DISABLE_PLC);
        // Chunk 1 (512 MiB): DST_PHYSICAL + REMAP + DISABLE_PLC + SYS flush
        assert_eq!(
            buf[19],
            LAUNCH_DMA_PHYS_MEMSET_FLUSH | LAUNCH_DMA_DISABLE_PLC
        );
        // Semaphore release seq=13
        assert_eq!(buf[23], 13);
        assert_eq!(buf[25], LAUNCH_DMA_SEMAPHORE_RELEASE_SYS);

        // 16B-aligned base with 4-byte unaligned tail: 16B bulk + 1B tail, flush only on tail.
        let (n_tail, cov_tail) = encode_phys_memset_zero_push(
            0x10_0000,
            0x1004,
            0x2_0000_2000,
            14,
            true,
            true,
            &mut buf,
        )
        .unwrap();
        assert_eq!(cov_tail, 0x1004);
        assert_eq!(buf[10], 0x100); // 0x1000 / 16
        assert_eq!(buf[12], LAUNCH_DMA_PHYS_MEMSET | LAUNCH_DMA_DISABLE_PLC);
        assert_eq!(buf[15], REMAP_COMPONENTS_1B);
        assert_eq!(buf[20], 4);
        assert_eq!(
            buf[22],
            LAUNCH_DMA_PHYS_MEMSET_FLUSH | LAUNCH_DMA_DISABLE_PLC
        );
        assert_eq!(buf[n_tail - 3], 14);

        // Overflow / crossing 49-bit boundary fails before writing.
        let mut untouched = [0xfeed_faceu32; MAX_PUSH_DWORDS];
        assert_eq!(
            encode_phys_memset_zero_push(
                (1u64 << 49) - 0x1000,
                0x2000,
                0x2_0000_2000,
                15,
                true,
                true,
                &mut untouched,
            ),
            None
        );
        assert!(untouched.iter().all(|&w| w == 0xfeed_face));
    }

    #[test]
    fn async_ce_selection_skips_grce_and_stubbed() {
        let mut rl = [0u8; 0x40];
        let mut valid = [false; 0x40];
        // GR0 on runlist 0; COPY0/COPY1 share GR0 runlist 0 (GRCE); COPY2 on rl 1; COPY3 on rl 2.
        rl[1] = 0;
        valid[1] = true;
        rl[9] = 0;
        valid[9] = true;
        rl[10] = 0;
        valid[10] = true;
        rl[11] = 1;
        valid[11] = true;
        rl[12] = 2;
        valid[12] = true;

        assert_eq!(
            select_async_ce_engine(&rl, &valid, |e| matches!(e, 9..=12)),
            Some((11, 1))
        );
        // If COPY2 is stubbed, skips to COPY3.
        assert_eq!(
            select_async_ce_engine(&rl, &valid, |e| matches!(e, 9 | 10 | 12)),
            Some((12, 2))
        );
        // Only GRCEs exposed -> returns None.
        assert_eq!(
            select_async_ce_engine(&rl, &valid, |e| matches!(e, 9 | 10)),
            None
        );
    }

    struct MockCeHw {
        regs: std::collections::BTreeMap<u64, u32>,
        busy: bool,
        preempt_ok: bool,
        submit_ok: bool,
        unbind_ok: bool,
        flush_ok: bool,
        stall_mmu_invalidate: bool,
        clear_on_pmc_reset: bool,
        pmc_clears: u32,
        pmc_restores: u32,
        disable_calls: u32,
        submit_calls: u32,
        unbind_calls: u32,
        bus_flushes: u32,
        mmu_cancels: u32,
        pending_sched_restore_mask: u32,
        pending_sched_orig_mask: u32,
        keep_sched_disabled_mask: u32,
    }

    impl MockCeHw {
        fn new() -> Self {
            let mut regs = std::collections::BTreeMap::new();
            regs.insert(REG_PMC_INTR_0, 0);
            regs.insert(
                REG_PMC_ENABLE,
                0x1fec_dff1 | crate::gpu::nvlink_gv100::PMC_ENABLE_ALL_CE,
            );
            regs.insert(REG_PFIFO_INTR_0, 0);
            regs.insert(REG_PFIFO_ENG_RUNLIST_BASE + 8 * 7, 0);
            regs.insert(REG_PFIFO_INTR_MMU_FAULT_ID, 0);
            regs.insert(REG_PFIFO_SCHED_DISABLE, 0);
            regs.insert(REG_PFIFO_PREEMPT, 0);
            regs.insert(REG_PFIFO_RUNLIST_EVENT, 0);
            regs.insert(REG_MMU_CTRL, 0x0001_8000);
            regs.insert(REG_MMU_FAULT_STATUS, 0);
            Self {
                regs,
                busy: false,
                preempt_ok: true,
                submit_ok: true,
                unbind_ok: true,
                flush_ok: true,
                stall_mmu_invalidate: false,
                clear_on_pmc_reset: true,
                pmc_clears: 0,
                pmc_restores: 0,
                disable_calls: 0,
                submit_calls: 0,
                unbind_calls: 0,
                bus_flushes: 0,
                mmu_cancels: 0,
                pending_sched_restore_mask: 0,
                pending_sched_orig_mask: 0,
                keep_sched_disabled_mask: 0,
            }
        }
    }

    impl ScrubCeHw for MockCeHw {
        fn rd32(&self, offset: u64) -> u32 {
            self.regs.get(&offset).copied().unwrap_or(0)
        }
        fn wr32(&mut self, offset: u64, value: u32) {
            if offset == REG_PMC_ENABLE {
                let prev = self.rd32(REG_PMC_ENABLE);
                let lce3_bit = crate::gpu::nvlink_gv100::gv100_ce_pmc_enable_bit_for_runlist(7);
                if (prev & lce3_bit) != 0 && (value & lce3_bit) == 0 {
                    self.pmc_clears += 1;
                } else if (prev & lce3_bit) == 0 && (value & lce3_bit) != 0 {
                    self.pmc_restores += 1;
                    if self.clear_on_pmc_reset {
                        self.regs.insert(REG_PFIFO_PREEMPT, 0);
                        self.regs.insert(REG_PFIFO_ENG_RUNLIST_BASE + 8 * 7, 0);
                        self.busy = false;
                    }
                }
            } else if offset == REG_MMU_INVALIDATE {
                if value == 0x8000_00e3 {
                    self.mmu_cancels += 1;
                    self.regs.insert(REG_PMC_INTR_0, 0);
                }
                let stored = if self.stall_mmu_invalidate {
                    value
                } else {
                    value & !0x8000_0000
                };
                self.regs.insert(offset, stored);
                return;
            } else if offset == REG_MMU_FAULT_STATUS && (value & 0x8000_0000) != 0 {
                self.regs.insert(REG_MMU_FAULT_STATUS, 0);
                return;
            }
            self.regs.insert(offset, value);
        }
        fn busy_us(&mut self, _us: u32) {}
        fn flush_bus(&mut self) -> bool {
            self.bus_flushes += 1;
            self.flush_ok
        }
        fn disable_channel(&mut self) {
            self.disable_calls += 1;
        }
        fn preempt_tsg(&mut self) -> bool {
            self.preempt_ok
        }
        fn submit_and_flush_runlist(&mut self) -> bool {
            self.submit_calls += 1;
            self.submit_ok
        }
        fn channel_busy_or_loaded(&mut self) -> bool {
            self.busy
        }
        fn unbind_channel(&mut self) -> bool {
            self.unbind_calls += 1;
            self.unbind_ok
        }
        fn pending_sched_restore_masks_mut(&mut self) -> Option<(&mut u32, &mut u32)> {
            Some((
                &mut self.pending_sched_restore_mask,
                &mut self.pending_sched_orig_mask,
            ))
        }
        fn keep_sched_disabled(&self, runlist: u32) -> bool {
            (self.keep_sched_disabled_mask & (1u32 << (runlist & 31))) != 0
        }
    }

    #[test]
    fn stop_scrub_ce_clean_path_skips_rc_reset() {
        let mut hw = MockCeHw::new();
        let out =
            stop_scrub_ce_with_rc(&mut hw, 7, crate::gpu::nvlink_gv100::PMC_ENABLE_ALL_CE, 16);
        assert_eq!(
            out,
            StopOutcome {
                retired: true,
                rc_recovered: false,
                fail_code: 0,
            }
        );
        assert_eq!(hw.pmc_clears, 0);
        assert_eq!(hw.unbind_calls, 1);
    }

    #[test]
    fn stop_scrub_ce_tsg_preempt_timeout_triggers_rc_reset_and_clears_retire_pending() {
        let mut hw = MockCeHw::new();
        // Simulate wedged TSG_PREEMPT (bit 20) + pending replayable & non-replayable MMU faults (#1069).
        hw.regs.insert(REG_PFIFO_PREEMPT, 1 << 20);
        hw.regs.insert(REG_PMC_INTR_0, 0x200);
        hw.regs.insert(REG_MMU_FAULT_STATUS, 0x8000_0001);
        hw.busy = true;
        let out =
            stop_scrub_ce_with_rc(&mut hw, 7, crate::gpu::nvlink_gv100::PMC_ENABLE_ALL_CE, 16);
        assert_eq!(
            out,
            StopOutcome {
                retired: true,
                rc_recovered: true,
                fail_code: 0,
            }
        );
        assert_eq!(hw.mmu_cancels, 1);
        assert_eq!(hw.pmc_clears, 1);
        assert_eq!(hw.pmc_restores, 1);
        assert_eq!(hw.rd32(REG_MMU_FAULT_STATUS), 0);
        assert_eq!(hw.rd32(REG_PFIFO_PREEMPT) & (1 << 20), 0);
        assert_eq!(hw.rd32(REG_PFIFO_SCHED_DISABLE), 0);
        assert_eq!(hw.submit_calls, 1);
        assert_eq!(hw.unbind_calls, 1);
    }

    #[test]
    fn stop_scrub_ce_runlist_and_ccsr_timeouts_recover_via_rc_reset() {
        // ENG_RUNLIST(7) bit 20 stuck -> RC reset clears it, rebuilds runlist, unbinds.
        let mut hw = MockCeHw::new();
        hw.regs.insert(REG_PFIFO_ENG_RUNLIST_BASE + 8 * 7, 1 << 20);
        let out =
            stop_scrub_ce_with_rc(&mut hw, 7, crate::gpu::nvlink_gv100::PMC_ENABLE_ALL_CE, 16);
        assert!(out.retired && out.rc_recovered);
        assert_eq!(hw.pmc_clears, 1);
        assert_eq!(hw.unbind_calls, 1);

        // CCSR stuck busy -> RC reset clears it, rebuilds runlist, unbinds.
        let mut hw2 = MockCeHw::new();
        hw2.busy = true;
        let out2 =
            stop_scrub_ce_with_rc(&mut hw2, 7, crate::gpu::nvlink_gv100::PMC_ENABLE_ALL_CE, 16);
        assert!(out2.retired && out2.rc_recovered);
        assert_eq!(hw2.pmc_clears, 1);
        assert_eq!(hw2.unbind_calls, 1);
    }

    #[test]
    fn stop_scrub_ce_fails_closed_when_bar0_reads_all_ones() {
        let mut hw = MockCeHw::new();
        hw.regs.insert(REG_PMC_ENABLE, u32::MAX);
        hw.regs.insert(REG_PFIFO_PREEMPT, 1 << 20);
        hw.clear_on_pmc_reset = false;
        let out = stop_scrub_ce_with_rc(
            &mut hw,
            7,
            crate::gpu::nvlink_gv100::gv100_ce_pmc_enable_bit_for_runlist(7),
            16,
        );
        assert!(!out.retired);
        assert!(!out.rc_recovered);
        assert_eq!(out.fail_code, FAIL_TSG_PREEMPT);
        assert_eq!(hw.unbind_calls, 0);
    }

    #[test]
    fn rc_recovery_fails_closed_on_mmu_stall_or_unbind_error_and_preserves_sched_disable() {
        let lce3_bit = crate::gpu::nvlink_gv100::gv100_ce_pmc_enable_bit_for_runlist(7);
        // 1. Pre-existing disable on runlist 7 (and another runlist bit 0x1) must be preserved.
        let mut hw = MockCeHw::new();
        hw.regs.insert(REG_PFIFO_SCHED_DISABLE, (1 << 7) | 1);
        hw.regs.insert(REG_PFIFO_PREEMPT, 1 << 20);
        assert!(reset_ce_and_clear_faults(&mut hw, 7, lce3_bit, 16));
        assert_eq!(hw.rd32(REG_PFIFO_SCHED_DISABLE), (1 << 7) | 1);

        // 2. Stalled MMU invalidate must fail recovery even if PMC reset cleared preempt bits.
        let mut hw_stall = MockCeHw::new();
        hw_stall.regs.insert(REG_PFIFO_PREEMPT, 1 << 20);
        hw_stall.stall_mmu_invalidate = true;
        let out = stop_scrub_ce_with_rc(&mut hw_stall, 7, lce3_bit, 8);
        assert!(!out.retired);
        assert!(!out.rc_recovered);
        assert_eq!(out.fail_code, FAIL_TSG_PREEMPT);
        assert_eq!(hw_stall.unbind_calls, 0);

        // 3. Unbind failure must fail closed with FAIL_UNBIND and keep retired == false.
        let mut hw_unbind = MockCeHw::new();
        hw_unbind.unbind_ok = false;
        let out_u = stop_scrub_ce_with_rc(&mut hw_unbind, 7, lce3_bit, 8);
        assert!(!out_u.retired);
        assert_eq!(out_u.fail_code, FAIL_UNBIND);

        // 4. Dirty CE topology ownership must keep async CE scheduling disabled while releasing
        //    an earlier RC hold whose saved original state was enabled.
        let mut hw_dirty = MockCeHw::new();
        hw_dirty.regs.insert(REG_PFIFO_SCHED_DISABLE, 1 << 7);
        hw_dirty.pending_sched_restore_mask = 1 << 7;
        hw_dirty.pending_sched_orig_mask = 0;
        hw_dirty.keep_sched_disabled_mask = 1 << 7;
        assert!(reset_ce_and_clear_faults(&mut hw_dirty, 7, 0, 16));
        assert_eq!(hw_dirty.rd32(REG_PFIFO_SCHED_DISABLE) & (1 << 7), 1 << 7);
        assert_eq!(hw_dirty.pending_sched_restore_mask, 0);
        assert_eq!(hw_dirty.pending_sched_orig_mask, 0);
    }
}
