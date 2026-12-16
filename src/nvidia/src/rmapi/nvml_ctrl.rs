//! NVML / `nvidia-smi -q` RM control handlers derived from REA of 580.178.04
//! (`nv-kernel.o_binary`) and verified against canonical stock Tesla V100-SXM2-32GB
//! captures.
//!
//! All handlers are `#[inline(never)]` to keep the main `gpu.rs` dispatch frame well
//! below the 1,024-byte kernel stack limit.
use crate::rmapi::ctrl_common::zero_slice;
use crate::rmapi::status;
use nv_rs_abi::NvStatus;

#[inline(always)]
fn get(buf: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes([
        buf[offset],
        buf[offset + 1],
        buf[offset + 2],
        buf[offset + 3],
    ])
}

use crate::le::idx::put_u32 as put;

#[inline(never)]
fn apply_words(buf: &mut [u8], words: &[(usize, u32)]) {
    for &(off, val) in words {
        if off + 4 <= buf.len() {
            put(buf, off, val);
        }
    }
}

/// BAR0 window of the GPU's PROM (`NV_PROM_DATA`, 1 MiB).
const PROM_BASE: u64 = 0x30_0000;
const PROM_BYTES: u32 = 0x10_0000;

/// 4 KiB-paged PROM reader over `PROM_BASE..PROM_BASE + PROM_BYTES`.
///
/// Caches the most recently fetched 4 KiB page in `page` and records the most
/// recently failed page offset in `failed_page` so scanning `prom_bit_header`
/// does not retry a failing page fetch on every candidate byte.
pub struct CachedPromPage<'a> {
    page: &'a mut [u8],
    cached_page: u32,
    failed_page: u32,
    read_failed: bool,
}

impl<'a> CachedPromPage<'a> {
    /// Creates a new paged reader backed by a 4 KiB scratch buffer.
    pub fn new(page: &'a mut [u8]) -> Self {
        Self {
            page,
            cached_page: u32::MAX,
            failed_page: u32::MAX,
            read_failed: false,
        }
    }

    /// Returns whether any `read32` call since the last `take_read_failure` failed
    /// to fetch its 4 KiB page, and clears the sticky flag for the next parse.
    pub fn take_read_failure(&mut self) -> bool {
        core::mem::replace(&mut self.read_failed, false)
    }

    /// Reads a little-endian 32-bit word at `addr` using `fetch_page(page_offset, buf)`.
    pub fn read32(&mut self, addr: u64, mut fetch_page: impl FnMut(u32, &mut [u8]) -> bool) -> u32 {
        let Some(off) = addr.checked_sub(PROM_BASE) else {
            return 0;
        };
        if off >= u64::from(PROM_BYTES) || self.page.len() < 4096 {
            return 0;
        }
        let off = off as u32;
        let pg = off & !0xfff;
        if pg == self.failed_page {
            self.read_failed = true;
            return 0;
        }
        if pg != self.cached_page {
            // Invalidate before calling `fetch_page` so a failing callback that
            // overwrote `self.page` cannot leave an older `cached_page` valid.
            self.cached_page = u32::MAX;
            if !fetch_page(pg, &mut self.page[..4096]) {
                self.failed_page = pg;
                self.read_failed = true;
                return 0;
            }
            self.cached_page = pg;
        }
        let idx = (off & 0xfff) as usize;
        let s = &self.page[..4096];
        if idx + 4 <= s.len() {
            u32::from_le_bytes([s[idx], s[idx + 1], s[idx + 2], s[idx + 3]])
        } else {
            0
        }
    }
}

/// Reads PROM byte `off` through 32-bit BAR0 reads.
#[inline(always)]
fn prom_u8(rd32: &mut impl FnMut(u64) -> u32, off: u32) -> u8 {
    let w = rd32(PROM_BASE + u64::from(off & !3));
    ((w >> ((off & 3) * 8)) & 0xff) as u8
}

/// Scans the first 4 KiB of the PROM for a usable BIT header
/// (`ff b8 "BIT" 00`) and returns `(bit_offset, header_bytes, token_bytes, token_count)`.
///
/// `verify` selects the callers' contract: the unchecked path stops at the first
/// signature whose sizes are unusable, while the checksummed path skips it and keeps
/// scanning until it finds a header whose `hdr_sz` bytes sum to zero.
fn prom_bit_scan(rd32: &mut impl FnMut(u64) -> u32, verify: bool) -> Option<(u32, u32, u32, u32)> {
    let mut off = 0u32;
    while off + 12 <= 0x1000 {
        if prom_u8(rd32, off) == 0xff
            && prom_u8(rd32, off + 1) == 0xb8
            && prom_u8(rd32, off + 2) == b'B'
            && prom_u8(rd32, off + 3) == b'I'
            && prom_u8(rd32, off + 4) == b'T'
            && prom_u8(rd32, off + 5) == 0x00
        {
            let hdr_sz = u32::from(prom_u8(rd32, off + 8));
            let tok_sz = u32::from(prom_u8(rd32, off + 9));
            let tok_cnt = u32::from(prom_u8(rd32, off + 10));
            if hdr_sz < 12 || tok_sz < 6 || tok_cnt == 0 || tok_cnt > 64 {
                if !verify {
                    return None;
                }
            } else if !verify {
                return Some((off, hdr_sz, tok_sz, tok_cnt));
            } else if off.saturating_add(hdr_sz) <= PROM_BYTES {
                let mut sum = 0u8;
                let mut k = 0u32;
                while k < hdr_sz {
                    sum = sum.wrapping_add(prom_u8(rd32, off + k));
                    k += 1;
                }
                if sum == 0 {
                    return Some((off, hdr_sz, tok_sz, tok_cnt));
                }
            }
        }
        off += 1;
    }
    None
}

/// Finds the BIT header when its sizes are usable; the first signature is authoritative.
fn prom_bit_header(rd32: &mut impl FnMut(u64) -> u32) -> Option<(u32, u32, u32, u32)> {
    prom_bit_scan(rd32, false)
}

/// Data pointer of the BIT token entry at `p` (16-bit, or 32-bit for 8-byte entries).
fn prom_bit_token_pointer(rd32: &mut impl FnMut(u64) -> u32, p: u32, tok_sz: u32) -> u32 {
    if tok_sz >= 8 {
        u32::from_le_bytes([
            prom_u8(rd32, p + 4),
            prom_u8(rd32, p + 5),
            prom_u8(rd32, p + 6),
            prom_u8(rd32, p + 7),
        ])
    } else {
        u32::from(u16::from_le_bytes([
            prom_u8(rd32, p + 4),
            prom_u8(rd32, p + 5),
        ]))
    }
}

/// Reads `(bios_version, oem_version)` from the GPU's PROM BIT `'B'` (`BIOSDATA`) token
/// at BAR0 `0x30_0000` without allocating a ROM buffer on the stack.
#[inline(never)]
pub fn read_prom_bios_version(mut rd32: impl FnMut(u64) -> u32) -> Option<(u32, u8)> {
    let (bit_off, hdr_sz, tok_sz, tok_cnt) = prom_bit_header(&mut rd32)?;
    let mut i = 0u32;
    while i < tok_cnt {
        let p = bit_off + hdr_sz + i * tok_sz;
        if prom_u8(&mut rd32, p) == 0x42 {
            let dptr = prom_bit_token_pointer(&mut rd32, p, tok_sz);
            if dptr < 0x10000 {
                let bver = u32::from_le_bytes([
                    prom_u8(&mut rd32, dptr),
                    prom_u8(&mut rd32, dptr + 1),
                    prom_u8(&mut rd32, dptr + 2),
                    prom_u8(&mut rd32, dptr + 3),
                ]);
                let oem = prom_u8(&mut rd32, dptr + 4);
                if bver != 0 && bver != 0xffff_ffff {
                    return Some((bver, oem));
                }
            }
        }
        i += 1;
    }
    None
}

/// The VBIOS ECC gate of 580.178.04, read from the PROM BIT `'i'` (`0x69`) tokens: bit 0 of
/// data byte `0x43`, as `Some(bit)`, or `None` where stock leaves the gate unset.
///
/// `_nv037435rm` visits every BIT token (loop counter against the header's token count,
/// continue at `0x261250`) and handles each `'i'` token the same way [D]:
/// - data version above 2: logged and skipped (`0x261a8c` -> `0x262c28`);
/// - data version 2 with a size above `0x43`: `cmp ecx,0x43; jbe` at `0x26321f` falls
///   through, OBJVBIOS+0x2c2 = 1 and OBJVBIOS+0x53c = unpacked slot 43 (`[r11+0xac]`), which
///   is data byte `0x43` under every format with 20 or more trailing bytes;
/// - data version 2 with a size of `0x43` or less, and versions 0/1: OBJVBIOS+0x53c = 0
///   (`0x262e94`), OBJVBIOS+0x2c2 untouched.
///
/// +0x2c2 is written nowhere else in `_nv037435rm`, so it stays set once any `'i'` token set it,
/// while +0x53c follows the last `'i'` token handled. With +0x2c2 set and bit 0 of +0x53c
/// clear, on silicon (GPU+0x90e and GPU+0x4de2 clear), stock:
/// - returns `NV_ERR_NOT_SUPPORTED` from `0x2080012f` (`_nv031075rm+0x8b6`) [D];
/// - does not enable FB/L2 ECC in MemorySystem ECC init (`_nv044618rm`) [D];
/// - does not load the InfoROM `EEN` object, id 0xf (`_nv037353rm`) [D].
///
/// A token whose data does not fit the PROM window is skipped, standing in for a failed
/// unpack (`_nv060179rm` non-zero -> `0x261ba1` -> next token).
///
/// This repeats the BIT walk of `gpu::rom_bit` on purpose: that module parses a ROM image
/// copied into a buffer, while this one reads the PROM through 32-bit BAR0 reads with no
/// stack buffer (kernel frames are capped at 1 KiB), like `read_prom_bios_version`.
#[inline(never)]
pub fn read_prom_vbios_ecc_capable(mut rd32: impl FnMut(u64) -> u32) -> Option<bool> {
    const TOKEN_INFO: u8 = 0x69;
    const ECC_FLAGS_BYTE: u32 = 0x43;
    let (bit_off, hdr_sz, tok_sz, tok_cnt) = prom_bit_header(&mut rd32)?;
    let mut gate_set = false;
    let mut gate_bit = false;
    let mut i = 0u32;
    while i < tok_cnt {
        let p = bit_off + hdr_sz + i * tok_sz;
        i += 1;
        if prom_u8(&mut rd32, p) != TOKEN_INFO {
            continue;
        }
        let version = prom_u8(&mut rd32, p + 1);
        if version > 2 {
            continue;
        }
        let size = u32::from(u16::from_le_bytes([
            prom_u8(&mut rd32, p + 2),
            prom_u8(&mut rd32, p + 3),
        ]));
        let dptr = prom_bit_token_pointer(&mut rd32, p, tok_sz);
        if dptr >= PROM_BYTES || size > PROM_BYTES - dptr {
            continue;
        }
        if version == 2 && size > ECC_FLAGS_BYTE {
            gate_set = true;
            gate_bit = prom_u8(&mut rd32, dptr + ECC_FLAGS_BYTE) & 1 != 0;
        } else {
            gate_bit = false;
        }
    }
    if gate_set {
        Some(gate_bit)
    } else {
        None
    }
}

/// The chip SKU in the VBIOS: the first three characters of the 12-byte string at BIT `'i'`
/// data + 0x30 (envytools `envy_bios_parse_bit_i`, field `unk30`). It is the `chipSku` that
/// `NV2080_CTRL_CMD_GPU_GET_CHIP_DETAILS` puts between the PCI device id and the chip revision
/// (`GPU_PART_NUMBER_FMT` "%04X-%s-%X%X", `NV2080_MAX_CHIP_SKU_LENGTH` = 4). Returns the SKU
/// NUL-terminated, or `None` unless the three characters are ASCII alphanumerics (a blank
/// field, or bytes of a PRI error word).
pub fn chip_sku_from_bit_i(info: &[u8]) -> Option<[u8; 4]> {
    let sku = info.get(0x30..0x33)?;
    if !sku.iter().all(u8::is_ascii_alphanumeric) {
        return None;
    }
    Some([sku[0], sku[1], sku[2], 0])
}

/// Reads the chip SKU ([`chip_sku_from_bit_i`]) through the PROM window: the first BIT `'i'`
/// token with data version 2 and at least 0x33 data bytes.
#[inline(never)]
pub fn read_prom_chip_sku(mut rd32: impl FnMut(u64) -> u32) -> Option<[u8; 4]> {
    const TOKEN_INFO: u8 = 0x69;
    const SKU_END: u32 = 0x33;
    let (bit_off, hdr_sz, tok_sz, tok_cnt) = prom_bit_header(&mut rd32)?;
    let mut i = 0u32;
    while i < tok_cnt {
        let p = bit_off + hdr_sz + i * tok_sz;
        i += 1;
        if prom_u8(&mut rd32, p) != TOKEN_INFO || prom_u8(&mut rd32, p + 1) != 2 {
            continue;
        }
        let size = u32::from(prom_u16(&mut rd32, p + 2));
        let dptr = prom_bit_token_pointer(&mut rd32, p, tok_sz);
        if size < SKU_END {
            continue;
        }
        if dptr == 0 || dptr > PROM_BYTES - SKU_END {
            return None;
        }
        let mut info = [0u8; SKU_END as usize];
        let mut j = 0x30u32;
        while j < SKU_END {
            info[j as usize] = prom_u8(&mut rd32, dptr + j);
            j += 1;
        }
        return chip_sku_from_bit_i(&info);
    }
    None
}

/// Finds the BIT header when its 8-bit checksum
/// (`sum(bytes[0..hdr_sz]) == 0 mod 256`) passes, skipping unusable candidates.
fn prom_bit_header_checked(rd32: &mut impl FnMut(u64) -> u32) -> Option<(u32, u32, u32, u32)> {
    prom_bit_scan(rd32, true)
}

/// Per-board P0 / Boost / CUDA_MAX clock ratings (kHz) parsed from the GPU's PROM VBIOS
/// (`BIT 'C'` Clock Domains 3.0/3.5 + `BIT 'P'` P-state 5.0 / Virtual P-state 2.0).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VbiosP0Clocks {
    pub base_gpc_khz: u32,
    /// Clock for virtual P-state 0x400: the TURBO_BOOST entry (header byte 7), as stock does.
    /// Stock returns NOT_SUPPORTED when that index is not valid. The BOOST and CUDA_MAX
    /// fallbacks are not from stock.
    pub boost_gpc_khz: u32,
    pub cuda_max_gpc_khz: u32,
    pub p0_mclk_khz: u32,
}

#[inline(always)]
fn prom_u16(rd32: &mut impl FnMut(u64) -> u32, off: u32) -> u16 {
    u16::from_le_bytes([prom_u8(rd32, off), prom_u8(rd32, off + 1)])
}

#[inline(always)]
fn prom_u32(rd32: &mut impl FnMut(u64) -> u32, off: u32) -> u32 {
    u32::from_le_bytes([
        prom_u8(rd32, off),
        prom_u8(rd32, off + 1),
        prom_u8(rd32, off + 2),
        prom_u8(rd32, off + 3),
    ])
}

/// Computes `(image0_end, expansion_delta)` from the PCI ROM `PCIR` chain (`_nv060069rm`:
/// BIT pointers past `image0_end` are shifted by the total UEFI/expansion image length).
fn prom_expansion_rom_delta(rd32: &mut impl FnMut(u64) -> u32) -> (u32, u32) {
    let mut off = 0u32;
    let mut image0_end = 0u32;
    let mut expansion_delta = 0u32;
    let mut idx = 0u32;
    while idx < 4 && off + 0x1c <= PROM_BYTES {
        if prom_u8(rd32, off) != 0x55 || prom_u8(rd32, off + 1) != 0xaa {
            break;
        }
        let pcir_off = u32::from(prom_u16(rd32, off + 0x18));
        let Some(pcir) = off.checked_add(pcir_off) else {
            break;
        };
        if pcir + 0x18 > PROM_BYTES {
            break;
        }
        if prom_u8(rd32, pcir) != b'P'
            || prom_u8(rd32, pcir + 1) != b'C'
            || prom_u8(rd32, pcir + 2) != b'I'
            || prom_u8(rd32, pcir + 3) != b'R'
        {
            break;
        }
        let img_len = u32::from(prom_u16(rd32, pcir + 0x10)).saturating_mul(512);
        if img_len == 0 {
            break;
        }
        let code_type = prom_u8(rd32, pcir + 0x14);
        let indicator = prom_u8(rd32, pcir + 0x15);
        if off == 0 {
            image0_end = img_len;
        } else if code_type == 0x03 {
            expansion_delta = expansion_delta.saturating_add(img_len);
        }
        if (indicator & 0x80) != 0 {
            break;
        }
        let Some(next) = off.checked_add(img_len) else {
            break;
        };
        off = next;
        idx += 1;
    }
    (image0_end, expansion_delta)
}

#[inline(always)]
fn adjust_prom_ptr(raw_ptr: u32, image0_end: u32, expansion_delta: u32) -> Option<u32> {
    if raw_ptr == 0 {
        return None;
    }
    let ptr = if image0_end != 0 && raw_ptr >= image0_end {
        raw_ptr.checked_add(expansion_delta)?
    } else {
        raw_ptr
    };
    (ptr < PROM_BYTES).then_some(ptr)
}

/// Clock (kHz) of virtual P-state `0x400` from the VBIOS Virtual P-state Table **1.0**
/// (`0x10`), which Maxwell ships instead of the 2.0 table. Table 1.0 has its own header
/// and entries, so it cannot share the 2.0 decoder in the caller. Static REA of NVIDIA
/// 580.178.04 (`reports/vpstate10-rea/byte16-to-0x400.md`) shows `_nv000272rm` routes header
/// byte 16 through `_nv013015rm` into internal slot `0x12`; `_nv058431rm` reads slot `0x12`
/// for virtual P-state `0x400`. The stock parser resolves this byte as a state key before
/// storing its internal index. Static REA resolves the selector to the zero-based row number,
/// counting skipped rows. This decoder reads that row directly and accepts registered P-state
/// values only. The analysis does not establish the clock-domain name: 850M's static
/// 1,803,000 kHz result remains a GPC2CLK hypothesis, not a hardware measurement. This function
/// returns the table value; downstream CUDA-facing scaling is separate.
///
/// Returns `None` for any other version, on a header that is not exactly the 1.0 layout,
/// when the selected entry's P-state byte is not in `0x01..=0x0f`, the declared table falls
/// outside the PROM, or its clock is outside the GPU range.
#[inline(never)]
fn prom_vpstate_v10_boost_khz(
    rd32: &mut impl FnMut(u64) -> u32,
    vpstate_raw: u32,
    image0_end: u32,
    expansion_delta: u32,
) -> Option<u32> {
    const HEADER_BYTES: u32 = 0x17;
    /// Header byte holding the zero-based Table 1.0 row index for slot `0x12` (`0x400`).
    const BOOST_ROW_BYTE: u32 = 16;
    const ENTRY_STRIDE: u32 = 7;

    let vptr = adjust_prom_ptr(vpstate_raw, image0_end, expansion_delta)?;
    // Check the version before reading anything else: a failed page fetch for another table's
    // bytes would discard the result of the 2.0 decoder.
    if vptr.checked_add(HEADER_BYTES)? > PROM_BYTES || prom_u8(rd32, vptr) != 0x10 {
        return None;
    }
    let entry_count = u32::from(prom_u8(rd32, vptr + 5));
    let boost_row = u32::from(prom_u8(rd32, vptr + BOOST_ROW_BYTE));
    if u32::from(prom_u8(rd32, vptr + 1)) != HEADER_BYTES
        || u32::from(prom_u8(rd32, vptr + 2)) != 5
        || u32::from(prom_u8(rd32, vptr + 3)) != 2
        || u32::from(prom_u8(rd32, vptr + 4)) != 1
        || entry_count == 0
        || boost_row >= entry_count
    {
        return None;
    }
    let entries = vptr.checked_add(HEADER_BYTES)?;
    let table_end = entries.checked_add(entry_count.checked_mul(ENTRY_STRIDE)?)?;
    if table_end > PROM_BYTES {
        return None;
    }
    let entry = entries.checked_add(boost_row.checked_mul(ENTRY_STRIDE)?)?;
    let pstate = prom_u8(rd32, entry);
    if !(1..=0x0f).contains(&pstate) {
        return None;
    }
    let khz = (u32::from(prom_u16(rd32, entry + 5)) & 0x3fff).saturating_mul(500);
    (100_000..=3_500_000).contains(&khz).then_some(khz)
}

/// P0 memory clock (kHz) from the VBIOS P-state Table **4.0** (`0x40`, Maxwell). The header is
/// version, header size, base entry size, clock-entry size, clock-entry count and entry count;
/// each entry is a P-state byte and base fields, then one clock entry per clock domain whose
/// low 14 bits are MHz. Clock domain 3 is the memory clock on GM10x (Nouveau `gk104_clk`
/// `nv_clk_src_mem`, VBIOS domain `0x03`). Stock `0x2080a026` reports, for each requested
/// domain, the value of the P-state its virtual P-state entry names (`_nv058431rm` ->
/// `_nv050458rm` -> `_nv050425rm`); on GM107 VBIOS that P-state is P0 (`0x0f`). Observed on
/// three GM107 boards, P0 domain 3 against stock's MCLK answer (#1251, #1279): GTX 850M 900
/// and 900000 kHz, Tesla M10 2600 and 2600000 kHz (all four dies), GTX 750 Ti 2700 and
/// 2700000 kHz.
///
/// Returns `None` for any other version, a header too small to hold domain 3, no P0 entry,
/// an entry outside the PROM, or a clock outside 100 MHz..=10 GHz.
#[inline(never)]
fn prom_pstate40_p0_mclk_khz(
    rd32: &mut impl FnMut(u64) -> u32,
    perf_table_raw: u32,
    image0_end: u32,
    expansion_delta: u32,
) -> Option<u32> {
    const MCLK_DOMAIN: u32 = 3;
    const P0: u8 = 0x0f;

    let pptr = adjust_prom_ptr(perf_table_raw, image0_end, expansion_delta)?;
    if pptr.checked_add(6)? > PROM_BYTES || prom_u8(rd32, pptr) != 0x40 {
        return None;
    }
    let header_bytes = u32::from(prom_u8(rd32, pptr + 1));
    let base_bytes = u32::from(prom_u8(rd32, pptr + 2));
    let clock_bytes = u32::from(prom_u8(rd32, pptr + 3));
    let clock_count = u32::from(prom_u8(rd32, pptr + 4));
    let entry_count = u32::from(prom_u8(rd32, pptr + 5));
    if header_bytes < 6 || base_bytes == 0 || clock_bytes < 2 || clock_count <= MCLK_DOMAIN {
        return None;
    }
    let stride = base_bytes.checked_add(clock_bytes.checked_mul(clock_count)?)?;
    let mut entry = pptr.checked_add(header_bytes)?;
    for _ in 0..entry_count {
        if entry.checked_add(stride)? > PROM_BYTES {
            return None;
        }
        if prom_u8(rd32, entry) == P0 {
            let clock = entry + base_bytes + MCLK_DOMAIN * clock_bytes;
            let khz = (u32::from(prom_u16(rd32, clock)) & 0x3fff).saturating_mul(1000);
            return (100_000..=10_000_000).contains(&khz).then_some(khz);
        }
        entry += stride;
    }
    None
}

const VBIOS_GPC_KHZ_RANGE: core::ops::RangeInclusive<u32> = 100_000..=3_500_000;
const VBIOS_MCLK_KHZ_RANGE: core::ops::RangeInclusive<u32> = 100_000..=10_000_000;

/// BIT `'C'` / `'P'` table pointers shared by the clock decoders.
struct PromPerfTables {
    clocks_table_raw: u32,
    perf_table_raw: u32,
    vpstate_raw: u32,
    perf_token_ptr: u32,
    perf_token_size: u32,
    image0_end: u32,
    expansion_delta: u32,
}

#[inline(never)]
fn prom_perf_tables(rd32: &mut impl FnMut(u64) -> u32) -> Option<PromPerfTables> {
    const TOKEN_CLOCK: u8 = 0x43;
    const TOKEN_PERF: u8 = 0x50;

    let (bit_off, hdr_sz, tok_sz, tok_cnt) = prom_bit_header_checked(&mut *rd32)?;
    let (image0_end, expansion_delta) = prom_expansion_rom_delta(&mut *rd32);

    let mut clocks_table_raw = 0u32;
    let mut perf_table_raw = 0u32;
    let mut vpstate_raw = 0u32;
    let mut perf_token_ptr = 0u32;
    let mut perf_token_size = 0u32;

    let mut i = 0u32;
    while i < tok_cnt {
        let p = bit_off + hdr_sz + i * tok_sz;
        i += 1;
        let tid = prom_u8(rd32, p);
        let tver = prom_u8(rd32, p + 1);
        let tsize = u32::from(prom_u16(rd32, p + 2));
        let Some(dptr) = adjust_prom_ptr(
            prom_bit_token_pointer(rd32, p, tok_sz),
            image0_end,
            expansion_delta,
        ) else {
            continue;
        };
        if tsize > PROM_BYTES - dptr {
            continue;
        }
        if tid == TOKEN_CLOCK && tver == 2 && tsize >= 12 {
            clocks_table_raw = prom_u32(rd32, dptr + 0x08);
        } else if tid == TOKEN_PERF && tver == 2 && tsize >= 4 {
            perf_table_raw = prom_u32(rd32, dptr);
            perf_token_ptr = dptr;
            perf_token_size = tsize;
            if tsize >= 0x3c {
                vpstate_raw = prom_u32(rd32, dptr + 0x38);
            }
        }
    }

    Some(PromPerfTables {
        clocks_table_raw,
        perf_table_raw,
        vpstate_raw,
        perf_token_ptr,
        perf_token_size,
        image0_end,
        expansion_delta,
    })
}

/// The PERF TEST SPEC record of the VBIOS as stock 580.178.04 keeps it (perf `+0x88198`) and
/// returns it through RM control `0x2080a034` (`_nv058407rm`), in reply byte order: bytes 0-5
/// and 8-19. Bytes 6-7 are never written by stock and stay 0 here.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PerfTestSpec {
    pub reply: [u8; 20],
}

/// Reads the PERF TEST SPEC table (BIT `'P'` version 2 data dword 17) from the PROM.
///
/// Stock (`_nv000248rm`, `reports/perf-test-spec-rea/`) reads header bytes 0-1, ignores the
/// version byte, and unpacks `3b1w1d4b` when the header size is 13 or `3b1w1d5b` when it is 14
/// or more. It stores `byte2 << 8`, the word at 3, the dword at 5, bytes 9-12 and
/// `byte13 << 8` (0 in the 13-byte form).
///
/// `None`, which keeps the zero reply, when there is no version 2 `'P'` token reaching dword
/// 17, the pointer is 0, the header size is below 13 (stock: `0xffff`, record not written), or
/// the table runs past the PROM window (stock: unpack error, record not written). For pointer
/// 0 this deliberately differs from stock, which reads the image header at offset 0 as a table.
#[inline(never)]
pub fn read_prom_perf_test_spec(mut rd32: impl FnMut(u64) -> u32) -> Option<PerfTestSpec> {
    let tables = prom_perf_tables(&mut rd32)?;
    if tables.perf_token_size < 0x48 {
        return None;
    }
    let raw = prom_u32(&mut rd32, tables.perf_token_ptr + 0x44);
    let ptr = adjust_prom_ptr(raw, tables.image0_end, tables.expansion_delta)?;
    let size = if ptr.checked_add(2)? <= PROM_BYTES {
        prom_u8(&mut rd32, ptr + 1)
    } else {
        return None;
    };
    let long = match size {
        0..=12 => return None,
        13 => false,
        _ => true,
    };
    if ptr.checked_add(if long { 14 } else { 13 })? > PROM_BYTES {
        return None;
    }
    let mut reply = [0u8; 20];
    put(&mut reply, 0, u32::from(prom_u8(&mut rd32, ptr + 2)) << 8);
    crate::le::idx::put_u16(&mut reply, 4, prom_u16(&mut rd32, ptr + 3));
    put(&mut reply, 8, prom_u32(&mut rd32, ptr + 5));
    let mut k = 0u32;
    while k < 4 {
        reply[12 + k as usize] = prom_u8(&mut rd32, ptr + 9 + k);
        k += 1;
    }
    if long {
        put(&mut reply, 16, u32::from(prom_u8(&mut rd32, ptr + 13)) << 8);
    }
    Some(PerfTestSpec { reply })
}

/// Decodes the Clock Domains 3.0/3.5 header (`BIT 'C'[2]`, `clocksHAL` at `+4`, `_nv059905rm`),
/// returning `(cptr, gpc_idx, gpc_div2, mclk_idx)`.
fn prom_clocks_domain_map(
    rd32: &mut impl FnMut(u64) -> u32,
    clocks_table_raw: u32,
    image0_end: u32,
    expansion_delta: u32,
) -> Option<(u32, u32, bool, u32)> {
    let cptr = adjust_prom_ptr(clocks_table_raw, image0_end, expansion_delta)?;
    if cptr + 5 > PROM_BYTES {
        return None;
    }
    let cver = prom_u8(rd32, cptr);
    let chsz = prom_u8(rd32, cptr + 1);
    if !matches!(cver, 0x10 | 0x35) || chsz < 5 {
        return None;
    }
    let clocks_hal = prom_u8(rd32, cptr + 4);
    let (gpc_idx, gpc_div2, mclk_idx) = match clocks_hal {
        0 | 1 => (0u32, true, 3u32), // GP100/GP102/GP104/GP106: clk[0]=GPC2CLK, clk[3]=MCLK
        2 => (0u32, true, 2u32),     // GP102/GP104/GP107/GP108: clk[0]=GPC2CLK, clk[2]=MCLK
        3..=9 => (0u32, false, 2u32), // GV100+: clk[0]=GPCCLK, clk[2]=MCLK
        _ => return None,
    };
    Some((cptr, gpc_idx, gpc_div2, mclk_idx))
}

/// Factory overclock overrides parsed from `BIT 'P'` v2 `+0x98` (v1.0 table).
///
/// Observed in stock 580.196.07 on factory-overclocked Pascal boards (e.g. Zotac
/// GTX 1070 AMP Extreme `19da:1435`, VBIOS `86.04.50.00.98`, verified against the
/// live PMU supersurface `CLK_DOMAIN` / `VPSTATE` tables and `nvidia-smi -q`):
/// - Header (6 bytes): `[ver=0x10, hdr_sz>=6, s1_esz>=5, s1_cnt, s2_esz>=5, s2_cnt]`.
/// - Section 1 (`s1_cnt * s1_esz`): signed kHz deltas `[type: u8, delta_khz: i32]`
///   for overclockable `MASTER` clock domains in `BIT 'C'` order (e.g. `[0]` GPC2CLK,
///   `[1]` MCLK), applied to `CLK_DOMAIN+0x24` and P0 MCLK.
/// - Section 2 (`s2_cnt * s2_esz`): absolute kHz targets `[type: u8, freq_khz: u32]`
///   for factory-overclocked VPSTATE ratings (`[0]` RATED_TDP / Base, `[1]` TURBO_BOOST /
///   Boost), stored in GPC2CLK kHz when `gpc_div2` is true and GPCCLK kHz otherwise.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct VbiosFactoryOcOverlay {
    pub base_gpc_khz: Option<u32>,
    pub boost_gpc_khz: Option<u32>,
    pub mclk_delta_khz: i32,
    pub preserve_cuda_max: bool,
}

/// Checks whether Virtual P-state 2.0 defines a distinct valid `CUDA_MAX` entry (`cuda_idx !=
/// turbo_idx`), so overlaying `TURBO_BOOST` does not clobber an independent `CUDA_MAX` rating.
#[inline(never)]
fn vpstate_v20_has_distinct_cuda_max(
    rd32: &mut impl FnMut(u64) -> u32,
    vpstate_raw: u32,
    image0_end: u32,
    expansion_delta: u32,
    gpc_idx: u32,
    gpc_div2: bool,
) -> bool {
    let Some(vptr) = adjust_prom_ptr(vpstate_raw, image0_end, expansion_delta) else {
        return false;
    };
    if vptr + 12 > PROM_BYTES {
        return false;
    }
    let vver = prom_u8(rd32, vptr);
    if !matches!(vver, 0x20 | 0x21) {
        return false;
    }
    let vhsz = u32::from(prom_u8(rd32, vptr + 1));
    let vbsz = u32::from(prom_u8(rd32, vptr + 2));
    let vbcnt = u32::from(prom_u8(rd32, vptr + 3));
    let vcsz = u32::from(prom_u8(rd32, vptr + 4));
    let vccnt = u32::from(prom_u8(rd32, vptr + 5));
    if vhsz < 12
        || vptr.saturating_add(vhsz) > PROM_BYTES
        || vbsz < 1
        || vcsz < 4
        || vbcnt > 32
        || vccnt > 32
        || gpc_idx >= vccnt
    {
        return false;
    }
    let turbo_idx = prom_u8(rd32, vptr + 7);
    let cuda_idx = prom_u8(rd32, vptr + 11);
    let cuda_u32 = u32::from(cuda_idx);
    if cuda_idx == turbo_idx || cuda_u32 >= vbcnt {
        return false;
    }
    let vstride = vbsz.saturating_add(vcsz.saturating_mul(vccnt));
    let entry = vptr
        .saturating_add(vhsz)
        .saturating_add(cuda_u32.saturating_mul(vstride));
    let co = entry
        .saturating_add(vbsz)
        .saturating_add(gpc_idx.saturating_mul(vcsz));
    if co.saturating_add(4) > PROM_BYTES {
        return false;
    }
    if vver == 0x20 && gpc_div2 && !(1..=0x0f).contains(&prom_u8(rd32, entry)) {
        return false;
    }
    (prom_u32(rd32, co) & 0x3fff) != 0
}

/// Reads optional `BIT 'P'` v2 `+0x98` Factory OC v1.0 overrides for P-state 5.0 boards.
///
/// Kept separate from [`read_prom_vbios_p0_clocks`] (matching
/// [`read_prom_vbios_vpstate_v10_boost_khz`]) so callers reading through a fallible ACPI
/// `_ROM` cache never let an unreadable optional Factory OC pointer/page discard valid
/// baseline P0 clocks, Maxwell VPSTATE 1.0 ratings, or ECC capability reads.
#[inline(never)]
pub fn read_prom_vbios_factory_oc(
    mut rd32: impl FnMut(u64) -> u32,
) -> Option<VbiosFactoryOcOverlay> {
    let tables = prom_perf_tables(&mut rd32)?;
    if tables.perf_token_size < 0x9c {
        return None;
    }
    // Only P-state 5.0 boards use BIT 'P'+0x98 Factory OC v1.0; reject Maxwell P-state 4.0
    // before touching +0x98 so an ACPI-only Maxwell ROM never fetches an unused page.
    let pstate50 = adjust_prom_ptr(
        tables.perf_table_raw,
        tables.image0_end,
        tables.expansion_delta,
    )
    .is_some_and(|pptr| prom_u8(&mut rd32, pptr) == 0x50);
    if !pstate50 {
        return None;
    }
    let factory_oc_raw = prom_u32(&mut rd32, tables.perf_token_ptr + 0x98);
    let optr = adjust_prom_ptr(factory_oc_raw, tables.image0_end, tables.expansion_delta)?;
    // Validate the version byte before reading the rest of the 6-byte header so an
    // unsupported table straddling a page boundary cannot trigger an unnecessary page fetch.
    if optr.checked_add(6)? > PROM_BYTES || prom_u8(&mut rd32, optr) != 0x10 {
        return None;
    }
    let hsz = u32::from(prom_u8(&mut rd32, optr + 1));
    let s1_esz = u32::from(prom_u8(&mut rd32, optr + 2));
    let s1_cnt = u32::from(prom_u8(&mut rd32, optr + 3));
    let s2_esz = u32::from(prom_u8(&mut rd32, optr + 4));
    let s2_cnt = u32::from(prom_u8(&mut rd32, optr + 5));
    if hsz < 6
        || s1_cnt > 32
        || s2_cnt > 32
        || (s1_cnt > 0 && s1_esz < 5)
        || (s2_cnt > 0 && s2_esz < 5)
    {
        return None;
    }
    let s1_start = optr.checked_add(hsz)?;
    let s1_bytes = s1_cnt.checked_mul(s1_esz)?;
    let s2_start = s1_start.checked_add(s1_bytes)?;
    let s2_bytes = s2_cnt.checked_mul(s2_esz)?;
    if s2_start.checked_add(s2_bytes)? > PROM_BYTES {
        return None;
    }

    let (cptr, gpc_idx, gpc_div2, mclk_idx) = prom_clocks_domain_map(
        &mut rd32,
        tables.clocks_table_raw,
        tables.image0_end,
        tables.expansion_delta,
    )?;

    let mut out = VbiosFactoryOcOverlay::default();

    // Section 1: map overclockable MASTER domains in Clock Domains 3.0/3.5 (`usage == 1`
    // with non-zero signed 16-bit MHz delta bounds at entry `+3..+7`) to find MCLK's slot.
    if s1_cnt > 0 {
        let chsz = u32::from(prom_u8(&mut rd32, cptr + 1));
        let cesz = u32::from(prom_u8(&mut rd32, cptr + 2));
        let ccnt = u32::from(prom_u8(&mut rd32, cptr + 3));
        let cend = cptr
            .checked_add(chsz)
            .and_then(|s| s.checked_add(ccnt.checked_mul(cesz)?));
        if cesz >= 7 && ccnt <= 32 && mclk_idx < ccnt && cend.is_some_and(|e| e <= PROM_BYTES) {
            let mut oc_slot = 0u32;
            let mut dom = 0u32;
            while dom < ccnt {
                let doff = cptr + chsz + dom * cesz;
                let usage = prom_u8(&mut rd32, doff) & 0x1f;
                let dmin_mhz = prom_u16(&mut rd32, doff + 3) as i16;
                let dmax_mhz = prom_u16(&mut rd32, doff + 5) as i16;
                if usage == 1 && (dmin_mhz != 0 || dmax_mhz != 0) {
                    if dom == mclk_idx {
                        if oc_slot < s1_cnt && dmin_mhz <= dmax_mhz {
                            let eo = s1_start + oc_slot * s1_esz;
                            if prom_u8(&mut rd32, eo) == 1 {
                                let delta_khz = prom_u32(&mut rd32, eo + 1) as i32;
                                let min_khz = i32::from(dmin_mhz).saturating_mul(1000);
                                let max_khz = i32::from(dmax_mhz).saturating_mul(1000);
                                if (min_khz..=max_khz).contains(&delta_khz) {
                                    out.mclk_delta_khz = delta_khz;
                                }
                            }
                        }
                        break;
                    }
                    oc_slot += 1;
                }
                dom += 1;
            }
        }
    }

    // Section 2: factory-overclocked VPSTATE targets (`[0]` Base / RATED_TDP, `[1]` Boost / TURBO_BOOST).
    let mut read_sec2_khz = |idx: u32| -> Option<u32> {
        if idx >= s2_cnt {
            return None;
        }
        let eo = s2_start + idx * s2_esz;
        if prom_u8(&mut rd32, eo) != 1 {
            return None;
        }
        let raw_khz = prom_u32(&mut rd32, eo + 1);
        let scaled = if gpc_div2 { raw_khz / 2 } else { raw_khz };
        VBIOS_GPC_KHZ_RANGE.contains(&scaled).then_some(scaled)
    };
    out.base_gpc_khz = read_sec2_khz(0);
    out.boost_gpc_khz = read_sec2_khz(1);
    if out.base_gpc_khz.is_none() && out.boost_gpc_khz.is_none() && out.mclk_delta_khz == 0 {
        return None;
    }
    if out.boost_gpc_khz.is_some() {
        out.preserve_cuda_max = vpstate_v20_has_distinct_cuda_max(
            &mut rd32,
            tables.vpstate_raw,
            tables.image0_end,
            tables.expansion_delta,
            gpc_idx,
            gpc_div2,
        );
    }
    Some(out)
}

/// Applies validated `BIT 'P'` `+0x98` Factory OC overrides onto decoded P0/VPSTATE clocks;
/// returns `clocks` unchanged when no overlay is present or if applying it would leave bounds.
pub fn with_factory_oc(
    clocks: Option<VbiosP0Clocks>,
    overlay: Option<VbiosFactoryOcOverlay>,
) -> Option<VbiosP0Clocks> {
    let (Some(orig), Some(oc)) = (clocks, overlay) else {
        return clocks;
    };
    let mut merged = orig;
    if let Some(oc_base) = oc.base_gpc_khz {
        merged.base_gpc_khz = oc_base;
    }
    if let Some(oc_boost) = oc.boost_gpc_khz {
        merged.boost_gpc_khz = oc_boost;
        if !oc.preserve_cuda_max {
            merged.cuda_max_gpc_khz = oc_boost;
        }
    }
    if oc.mclk_delta_khz != 0 && merged.p0_mclk_khz != 0 {
        let adj = i64::from(merged.p0_mclk_khz) + i64::from(oc.mclk_delta_khz);
        if u32::try_from(adj).is_ok_and(|v| VBIOS_MCLK_KHZ_RANGE.contains(&v)) {
            merged.p0_mclk_khz = adj as u32;
        }
    }
    merged.boost_gpc_khz = merged.boost_gpc_khz.max(merged.base_gpc_khz);
    merged.cuda_max_gpc_khz = merged.cuda_max_gpc_khz.max(merged.base_gpc_khz);
    if !VBIOS_GPC_KHZ_RANGE.contains(&merged.base_gpc_khz)
        || !VBIOS_GPC_KHZ_RANGE.contains(&merged.boost_gpc_khz)
        || !VBIOS_GPC_KHZ_RANGE.contains(&merged.cuda_max_gpc_khz)
        || !VBIOS_MCLK_KHZ_RANGE.contains(&merged.p0_mclk_khz)
    {
        return Some(orig);
    }
    Some(merged)
}

/// Reads per-board `(base_gpc_khz, boost_gpc_khz, p0_mclk_khz)` from PROM VBIOS tables
/// (`BIT 'C'` Clock Domains 3.0/3.5 `_nv013024rm`/`_nv059905rm`, `BIT 'P'` P-state 5.0
/// `_nv013091rm`/`_nv013087rm`/`_nv000258rm`, Virtual P-state 2.0 `_nv013055rm`) through
/// 32-bit BAR0 reads with no stack ROM buffer. A Maxwell P-state 4.0 table yields only
/// `p0_mclk_khz`; the graphics clocks stay 0, which means "not provided". Optional
/// `BIT 'P'` `+0x98` Factory OC overrides are decoded separately by
/// [`read_prom_vbios_factory_oc`] (or combined via [`read_prom_vbios_clocks`]).
#[inline(never)]
pub fn read_prom_vbios_p0_clocks(mut rd32: impl FnMut(u64) -> u32) -> Option<VbiosP0Clocks> {
    let PromPerfTables {
        clocks_table_raw,
        perf_table_raw,
        vpstate_raw,
        perf_token_ptr: _,
        perf_token_size: _,
        image0_end,
        expansion_delta,
        ..
    } = prom_perf_tables(&mut rd32)?;

    // Maxwell (P-state Table 4.0): only the P0 memory clock is taken. The graphics clocks of
    // this table are not decoded here, and the Virtual P-state 1.0 table has its own entry
    // point (`read_prom_vbios_vpstate_v10_boost_khz`), so a failed read for it cannot discard
    // this result.
    if let Some(p0_mclk_khz) =
        prom_pstate40_p0_mclk_khz(&mut rd32, perf_table_raw, image0_end, expansion_delta)
    {
        return Some(VbiosP0Clocks {
            base_gpc_khz: 0,
            boost_gpc_khz: 0,
            cuda_max_gpc_khz: 0,
            p0_mclk_khz,
        });
    }

    // 1. Decode clock domain index map from BIT 'C'[2] (`clocksHAL` at header +4, `_nv059905rm`).
    let (_cptr, gpc_idx, gpc_div2, mclk_idx) =
        prom_clocks_domain_map(&mut rd32, clocks_table_raw, image0_end, expansion_delta)?;
    let gpc_scale = if gpc_div2 { 500u32 } else { 1000u32 };

    // 2. Parse P-state Table 5.0 (`0x50`) for P0 (`level == 0x0f`).
    let mut p0_gpc_nom = 0u32;
    let mut p0_gpc_max = 0u32;
    let mut p0_mclk_mhz = 0u32;
    if let Some(pptr) = adjust_prom_ptr(perf_table_raw, image0_end, expansion_delta) {
        if pptr < PROM_BYTES && prom_u8(&mut rd32, pptr) == 0x40 {
            // A Maxwell P-state 4.0 table without a usable P0 memory clock (see above): keep
            // arch defaults instead of partially overlaying VPSTATE without P-state 5.0
            // validation.
            return None;
        }
        if pptr + 10 <= PROM_BYTES && prom_u8(&mut rd32, pptr) == 0x50 {
            let phsz = u32::from(prom_u8(&mut rd32, pptr + 1));
            let bsz = u32::from(prom_u8(&mut rd32, pptr + 2));
            let bcnt = u32::from(prom_u8(&mut rd32, pptr + 3));
            let csz = u32::from(prom_u8(&mut rd32, pptr + 4));
            let ccnt = u32::from(prom_u8(&mut rd32, pptr + 5));
            let entry_stride = bsz.saturating_add(csz.saturating_mul(ccnt));
            if phsz >= 10
                && bsz >= 2
                && bcnt <= 16
                && csz >= 6
                && ccnt <= 32
                && gpc_idx < ccnt
                && mclk_idx < ccnt
            {
                let mut pi = 0u32;
                while pi < bcnt {
                    let eo = pptr
                        .saturating_add(phsz)
                        .saturating_add(pi.saturating_mul(entry_stride));
                    if eo.saturating_add(entry_stride) > PROM_BYTES {
                        break;
                    }
                    if prom_u8(&mut rd32, eo) == 0x0f {
                        let gpc_off = eo + bsz + gpc_idx * csz;
                        let gpc_w0 = u32::from(prom_u16(&mut rd32, gpc_off)) & 0x3fff;
                        let gpc_d1 = prom_u32(&mut rd32, gpc_off + 2);
                        p0_gpc_nom = gpc_w0;
                        p0_gpc_max = (gpc_d1 >> 14) & 0x3fff;

                        let mclk_off = eo + bsz + mclk_idx * csz;
                        let mclk_w0 = u32::from(prom_u16(&mut rd32, mclk_off)) & 0x3fff;
                        let mclk_d1 = prom_u32(&mut rd32, mclk_off + 2);
                        p0_mclk_mhz = mclk_w0.max((mclk_d1 >> 14) & 0x3fff);
                        break;
                    }
                    pi += 1;
                }
            }
        }
    }

    // 3. Overlay Virtual P-state Table 2.0 (`0x20`/`0x21`, `_nv013055rm`) for Base / Boost / CUDA_MAX.
    let mut vp_base_gpc = 0u32;
    let mut vp_boost_gpc = 0u32;
    let mut vp_cuda_gpc = 0u32;
    let mut vp_mclk_mhz = 0u32;
    if let Some(vptr) = adjust_prom_ptr(vpstate_raw, image0_end, expansion_delta) {
        if vptr + 11 <= PROM_BYTES {
            let vver = prom_u8(&mut rd32, vptr);
            let vhsz = u32::from(prom_u8(&mut rd32, vptr + 1));
            let vbsz = u32::from(prom_u8(&mut rd32, vptr + 2));
            let vbcnt = u32::from(prom_u8(&mut rd32, vptr + 3)); // entry count
            let vcsz = u32::from(prom_u8(&mut rd32, vptr + 4));
            let vccnt = u32::from(prom_u8(&mut rd32, vptr + 5)); // clocks per entry
            let vstride = vbsz.saturating_add(vcsz.saturating_mul(vccnt));
            if matches!(vver, 0x20 | 0x21)
                && vhsz >= 11
                && vptr.saturating_add(vhsz) <= PROM_BYTES
                && vbsz >= 1
                && vcsz >= 4
                && vbcnt <= 32
                && vccnt <= 32
            {
                let rated_idx = prom_u8(&mut rd32, vptr + 6); // semantic 0x11 RATED_TDP (Base)
                let turbo_idx = prom_u8(&mut rd32, vptr + 7); // semantic 0x12 TURBO_BOOST
                let boost_idx = prom_u8(&mut rd32, vptr + 8); // semantic 0x10 BOOST
                let cuda_idx = if vhsz >= 12 {
                    prom_u8(&mut rd32, vptr + 11) // semantic 0x13 CUDA_MAX
                } else {
                    0xff
                };
                let pascal_vpstate = vver == 0x20 && gpc_div2;
                let mut read_vp_clk = |idx: u8, clk_idx: u32| -> u32 {
                    let idx_u32 = u32::from(idx);
                    if idx_u32 >= vbcnt || clk_idx >= vccnt {
                        return 0;
                    }
                    let entry = vptr
                        .saturating_add(vhsz)
                        .saturating_add(idx_u32.saturating_mul(vstride));
                    let co = entry
                        .saturating_add(vbsz)
                        .saturating_add(clk_idx.saturating_mul(vcsz));
                    // The Pascal 2.0 decoder accepts P-state bytes 1 through 15.
                    if co.saturating_add(4) > PROM_BYTES
                        || (pascal_vpstate && !(1..=0x0f).contains(&prom_u8(&mut rd32, entry)))
                    {
                        return 0;
                    }
                    prom_u32(&mut rd32, co) & 0x3fff
                };
                let raw_rated = read_vp_clk(rated_idx, gpc_idx);
                let mut raw_turbo = read_vp_clk(turbo_idx, gpc_idx);
                let raw_boost = read_vp_clk(boost_idx, gpc_idx);
                let raw_cuda = read_vp_clk(cuda_idx, gpc_idx);
                if pascal_vpstate
                    && !VBIOS_GPC_KHZ_RANGE.contains(&raw_turbo.saturating_mul(gpc_scale))
                {
                    raw_turbo = 0;
                }

                vp_base_gpc = if raw_rated != 0 { raw_rated } else { raw_boost };
                vp_boost_gpc = if raw_turbo != 0 {
                    raw_turbo
                } else if raw_boost != 0 {
                    raw_boost
                } else {
                    raw_cuda
                };
                vp_cuda_gpc = if raw_cuda != 0 {
                    raw_cuda
                } else if raw_turbo != 0 {
                    raw_turbo
                } else {
                    raw_boost
                };
                vp_mclk_mhz = read_vp_clk(rated_idx, mclk_idx);
                if vp_mclk_mhz == 0 {
                    vp_mclk_mhz = read_vp_clk(cuda_idx, mclk_idx);
                }
                if vp_mclk_mhz == 0 {
                    vp_mclk_mhz = read_vp_clk(turbo_idx, mclk_idx);
                }
            }
        }
    }

    let base_gpc_mhz = if vp_base_gpc != 0 {
        vp_base_gpc
    } else if p0_gpc_nom != 0 {
        p0_gpc_nom
    } else {
        p0_gpc_max
    };
    let boost_gpc_mhz = if vp_boost_gpc != 0 {
        vp_boost_gpc
    } else {
        p0_gpc_max
    };
    let cuda_max_gpc_mhz = if vp_cuda_gpc != 0 {
        vp_cuda_gpc
    } else {
        p0_gpc_max
    };
    let mclk_mhz = if p0_mclk_mhz != 0 {
        p0_mclk_mhz
    } else {
        vp_mclk_mhz
    };

    let base_gpc_khz = base_gpc_mhz.saturating_mul(gpc_scale);
    let boost_gpc_khz = boost_gpc_mhz.saturating_mul(gpc_scale).max(base_gpc_khz);
    let cuda_max_gpc_khz = cuda_max_gpc_mhz.saturating_mul(gpc_scale).max(base_gpc_khz);
    let p0_mclk_khz = mclk_mhz.saturating_mul(1000);

    if !VBIOS_GPC_KHZ_RANGE.contains(&base_gpc_khz)
        || !VBIOS_GPC_KHZ_RANGE.contains(&boost_gpc_khz)
        || !VBIOS_GPC_KHZ_RANGE.contains(&cuda_max_gpc_khz)
        || !VBIOS_MCLK_KHZ_RANGE.contains(&p0_mclk_khz)
    {
        return None;
    }

    Some(VbiosP0Clocks {
        base_gpc_khz,
        boost_gpc_khz,
        cuda_max_gpc_khz,
        p0_mclk_khz,
    })
}

/// 0x20800802 `NV2080_CTRL_CMD_BIOS_GET_INFO` (v1 converter, 16-byte top params +
/// `count * 8` nested list of `(index, data)` pairs) using live PROM BIT VBIOS version.
#[inline(never)]
pub fn bios_info_v1_with_version(
    bios_version: u32,
    oem_version: u8,
    params: &[u8],
    nested: &mut [u8],
) -> NvStatus {
    let count = match crate::rmapi::gpu::v1_info_list_nonzero_count(
        params,
        nested,
        crate::rmapi::gpu::BIOS_INFO_MAX_SIZE,
    ) {
        Ok(n) => n,
        Err(st) => return st,
    };
    for i in 0..count {
        let idx = get(nested, 8 * i);
        let val = match idx {
            0 => bios_version,
            1 => u32::from(oem_version),
            _ => return status::INVALID_ARGUMENT,
        };
        put(nested, 8 * i + 4, val);
    }
    status::OK
}

/// 0x20800802 `NV2080_CTRL_CMD_BIOS_GET_INFO` with default GV100 VBIOS fallback.
#[inline(never)]
pub fn bios_info_v1(params: &[u8], nested: &mut [u8]) -> NvStatus {
    bios_info_v1_with_version(0x8800_4300, 0x03, params, nested)
}

/// 0x2080013f `_nv057831rm` (`NV2080_CTRL_CMD_GPU_GET_OEM_BOARD_INFO`, 136 bytes),
/// populated from live SPI/PROM InfoROM `OBD` when available; returns `NOT_SUPPORTED`
/// when no live OBD object is present instead of fabricating a board serial number.
#[inline(never)]
pub fn gpu_oem_board_info_from_inforom(
    inforom: Option<&crate::gpu::inforom_spi::LiveInfoRom>,
    params: &mut [u8],
) -> NvStatus {
    if params.len() < 136 {
        return status::INVALID_PARAM_STRUCT;
    }
    zero_slice(params);
    let Some(obd) = inforom.and_then(|ir| ir.obd) else {
        return status::NOT_SUPPORTED;
    };
    put(params, 0x00, obd.build_date);
    if obd.marketing_name[0] != 0 {
        let mut i = 0usize;
        while i < 24 {
            params[0x04 + i] = core::hint::black_box(obd.marketing_name[i]);
            i += 1;
        }
    }
    if obd.serial_number[0] != 0 {
        let mut i = 0usize;
        while i < 16 {
            params[0x1c + i] = core::hint::black_box(obd.serial_number[i]);
            i += 1;
        }
    }
    if obd.part_number[0] != 0 {
        let mut i = 0usize;
        while i < 20 {
            params[0x44 + i] = core::hint::black_box(obd.part_number[i]);
            i += 1;
        }
    }
    status::OK
}

/// 0x2080013f `_nv057831rm` (`NV2080_CTRL_CMD_GPU_GET_OEM_BOARD_INFO`, 136 bytes).
/// Returns `NOT_SUPPORTED` when no live InfoROM OBD object is available instead of
/// fabricating a single-board V100-SXM2 serial number (`0322718017841`).
#[inline(never)]
pub fn gpu_oem_board_info(params: &mut [u8]) -> NvStatus {
    if params.len() < 136 {
        return status::INVALID_PARAM_STRUCT;
    }
    zero_slice(params);
    status::NOT_SUPPORTED
}

/// 0x208001a4 `_nv057788rm` -> `_nv030456rm` (`NV2080_CTRL_CMD_GPU_GET_ID_INFO` /
/// GPU part number, 16 bytes): `"1DB5-896-A1"`.
#[inline(never)]
pub fn gpu_part_number(device_id: u16, params: &mut [u8]) -> NvStatus {
    gpu_part_number_with_sku(device_id, *b"896\0", params)
}

/// 0x208001a4 with the chip SKU given (`chipSku`, NUL-terminated), revision A1.
#[inline(never)]
pub fn gpu_part_number_with_sku(device_id: u16, chip_sku: [u8; 4], params: &mut [u8]) -> NvStatus {
    if params.len() < 16 {
        return status::INVALID_PARAM_STRUCT;
    }
    zero_slice(params);
    put(params, 0x00, u32::from(device_id));
    params[0x04..0x08].copy_from_slice(&chip_sku);
    put(params, 0x08, 0x0000_000a); // major rev A
    put(params, 0x0c, 0x0000_0001); // minor rev 1
    status::OK
}

/// 0x20800156 `_nv057818rm` (`NV2080_CTRL_CMD_GPU_GET_INFOROM_IMAGE_VERSION`, 16 bytes),
/// populated from live SPI/PROM InfoROM `IMG` when available.
#[inline(never)]
pub fn gpu_inforom_image_version_from_inforom(
    inforom: Option<&crate::gpu::inforom_spi::LiveInfoRom>,
    params: &mut [u8],
) -> NvStatus {
    if params.len() < 16 {
        return status::INVALID_PARAM_STRUCT;
    }
    if let Some(ir) = inforom {
        let mut ver = [0u8; 16];
        if ir.format_image_version(&mut ver) {
            let mut i = 0usize;
            while i < 16 {
                params[i] = ver[i];
                i += 1;
            }
            return status::OK;
        }
    }
    zero_slice(params);
    status::NOT_SUPPORTED
}

/// 0x20800156 `_nv057818rm` -> `_nv037086rm` (`NV2080_CTRL_CMD_GPU_GET_INFOROM_IMAGE_VERSION`,
/// 16 bytes): returns `NOT_SUPPORTED` when no live InfoROM `IMG` object was read.
#[inline(never)]
pub fn gpu_inforom_image_version(params: &mut [u8]) -> NvStatus {
    if params.len() < 16 {
        return status::INVALID_PARAM_STRUCT;
    }
    zero_slice(params);
    status::NOT_SUPPORTED
}

/// 0x2080014b `_nv057819rm` -> `_nv037095rm` (`NV2080_CTRL_CMD_GPU_GET_INFOROM_OBJECT_VERSION`,
/// 5 bytes: `[type0, type1, type2, major, minor]`).
///
/// `pci_device_id` selects board-captured stock answers. GA104 (GeForce RTX 3070,
/// `0x2484`) and TU104GL (Quadro RTX 4000, `0x1eb1`) were recorded against stock
/// 595.104.02 on 2026-12-11 (`tools/ioctl_capture`, both dies): every queried object
/// answers OK — OBD 2.0 on GA104 / 1.1 on TU104GL, PWR/CFG/EEN/PBL 0.0. The single
/// table below has P100/GP102-era provenance and answers OBJECT_NOT_FOUND for
/// PWR/CFG plus wrong versions for EEN/PBL on those boards. The durable fix reads
/// the board's real InfoROM (the `gp100_inforom` pattern); until then the captured
/// boards get their captured answers and every other device keeps the prior table.
#[inline(never)]
pub fn gpu_inforom_object_version(params: &mut [u8], pci_device_id: u32) -> NvStatus {
    if params.len() < 5 {
        return status::INVALID_PARAM_STRUCT;
    }
    let tag = [params[0], params[1], params[2]];
    let dev = pci_device_id >> 16;
    if dev == 0x2484 || dev == 0x1eb1 {
        let (major, minor) = match &tag {
            b"OBD" => {
                if dev == 0x2484 {
                    (2, 0)
                } else {
                    (1, 1)
                }
            }
            b"PWR" | b"CFG" | b"EEN" | b"PBL" => (0, 0),
            b"ECC" => (5, 0),
            _ => return status::OBJECT_NOT_FOUND,
        };
        params[3] = major;
        params[4] = minor;
        return status::OK;
    }
    let (major, minor) = match &tag {
        b"OBD" => (1, 1),
        b"ECC" => (5, 0),
        b"EEN" => (1, 0),
        b"PBL" => (3, 0),
        _ => return status::OBJECT_NOT_FOUND, // 0x57 (matches stock for PWR/CFG)
    };
    params[3] = major;
    params[4] = minor;
    status::OK
}

/// 0x2080013f `NV2080_CTRL_CMD_GPU_GET_OEM_BOARD_INFO` on a Tesla P100 PCIe 16 GB, from the
/// InfoROM OBD object of its flash file system (`gpu::gp100_inforom`). The fields of
/// `NV2080_CTRL_GPU_GET_OEM_BOARD_INFO_PARAMS` (`ctrl2080gpu.h`) up to `board699PartNumber`
/// are, in order and size, the fields of `INFOROM_OBD_OBJECT_V1_XX` after its 8-byte header
/// (`ifrstruct.h`), so they are copied as they are: buildDate 0x00, marketingName 0x04,
/// serialNumber 0x1c, memory fields 0x2c..0x47, productPartNumber 0x47 ("Board Part
/// Number"), boardRevision 0x5b, boardType 0x5e, board699PartNumber 0x5f.
/// board965PartNumber (0x73) is not in a v1 OBD and stays 0. `NOT_SUPPORTED` without an
/// intact OBD.
#[inline(never)]
pub fn gp100_oem_board_info(
    inforom: Option<&crate::gpu::gp100_inforom::Gp100InfoRom>,
    params: &mut [u8],
) -> NvStatus {
    if params.len() < 136 {
        return status::INVALID_PARAM_STRUCT;
    }
    zero_slice(params);
    let Some(obd) = inforom.and_then(|ir| ir.obd()) else {
        return status::NOT_SUPPORTED;
    };
    let mut i = 0usize;
    while i < 0x73 {
        params[i] = core::hint::black_box(obd[8 + i]);
        i += 1;
    }
    status::OK
}

/// 0x20800156 `NV2080_CTRL_CMD_GPU_GET_INFOROM_IMAGE_VERSION` on a Tesla P100 PCIe 16 GB: the
/// IMG version string of the flash file system; `NOT_SUPPORTED` without an intact IMG.
#[inline(never)]
pub fn gp100_inforom_image_version(
    inforom: Option<&crate::gpu::gp100_inforom::Gp100InfoRom>,
    params: &mut [u8],
) -> NvStatus {
    if params.len() < 16 {
        return status::INVALID_PARAM_STRUCT;
    }
    zero_slice(params);
    let mut version = [0u8; 16];
    if !inforom.is_some_and(|ir| ir.image_version_into(&mut version)) {
        return status::NOT_SUPPORTED;
    }
    let mut i = 0usize;
    while i < 16 {
        params[i] = core::hint::black_box(version[i]);
        i += 1;
    }
    status::OK
}

/// 0x2080014b `NV2080_CTRL_CMD_GPU_GET_INFOROM_OBJECT_VERSION` on a Tesla P100 PCIe 16 GB: the
/// version in the object header in the flash file system. nvidia-smi's "OEM Object" is the
/// OBD answer, "ECC Object" the ECC one. An object the InfoROM does not hold (stock prints
/// "Power Management Object" N/A on these cards) answers `OBJECT_NOT_FOUND`, which
/// nvidia-smi shows as N/A.
#[inline(never)]
pub fn gp100_inforom_object_version(
    inforom: Option<&crate::gpu::gp100_inforom::Gp100InfoRom>,
    params: &mut [u8],
) -> NvStatus {
    if params.len() < 5 {
        return status::INVALID_PARAM_STRUCT;
    }
    let tag = [params[0], params[1], params[2]];
    match inforom.and_then(|ir| ir.object_version(&tag)) {
        Some((version, subversion)) => {
            params[3] = version;
            params[4] = subversion;
            status::OK
        }
        None => status::OBJECT_NOT_FOUND,
    }
}

/// 0x20800133 (`NV2080_CTRL_CMD_GPU_QUERY_ECC_CONFIGURATION`, 8 bytes).
#[inline(never)]
pub fn gpu_query_ecc_configuration(ecc_enabled: bool, params: &mut [u8]) -> NvStatus {
    if params.len() < 8 {
        return status::INVALID_PARAM_STRUCT;
    }
    let val = u32::from(ecc_enabled);
    put(params, 0, val);
    put(params, 4, val);
    status::OK
}

/// 0x2080b400 (`NV2080_CTRL_CMD_ECC_GET_AGGREGATE_ERROR_COUNTS`, 1440 bytes = 36 × 40-byte
/// `NV2080_CTRL_ECC_COUNTS` entries).
///
/// Unit index mapping verified directly from `libnvidia-ml.so.580.178.04` (`0xd8420` jump table
/// at `0x1be6c0` and `0xd87a0` parser):
/// - unit 0 (`0x000`): `LRF` (`NVML_MEMORY_LOCATION_REGISTER_FILE`)
/// - unit 1 (`0x028`): `CBU` (`NVML_MEMORY_LOCATION_CBU`)
/// - unit 3 (`0x078`): `L1TAG` (`NVML_MEMORY_LOCATION_L1_CACHE`)
/// - unit 4 (`0x0a0`): `SHM` (`NVML_MEMORY_LOCATION_L1_CACHE`)
/// - unit 8 (`0x140`): `LTC` (`NVML_MEMORY_LOCATION_L2_CACHE`)
/// - unit 9 (`0x168`): `DRAM` (`NVML_MEMORY_LOCATION_DEVICE_MEMORY`)
///
/// Each 40-byte `NV2080_CTRL_ECC_COUNTS` record layout (`0xd87ef`, `0xd8843`):
/// - `+0x00`: `flags` (`u32`, bit 0 = `VALID`, bit 1 = `UNIQUE_VALID`)
/// - `+0x08`: `correctedTotalCounts` (`u64`)
/// - `+0x10`: `correctedUniqueCounts` (`u64`)
/// - `+0x18`: `uncorrectedTotalCounts` (`u64`)
/// - `+0x20`: `uncorrectedUniqueCounts` (`u64`)
#[inline(never)]
pub fn ecc_aggregate_error_counts(ecc_enabled: bool, params: &mut [u8]) -> NvStatus {
    ecc_aggregate_error_counts_with_dram(ecc_enabled, 0, 0, params)
}

/// 0x2080b400 with live BAR0 FBPA DRAM SBE/DBE counts at `NV2080_ECC_UNITS_DRAM` (unit 9, `0x168`).
#[inline(never)]
pub fn ecc_aggregate_error_counts_with_dram(
    ecc_enabled: bool,
    dram_sbe: u64,
    dram_dbe: u64,
    params: &mut [u8],
) -> NvStatus {
    if params.len() < 1440 {
        return status::INVALID_PARAM_STRUCT;
    }
    zero_slice(params);
    if ecc_enabled {
        const WORDS: [(usize, u32); 6] = [
            (0x000, 0x3), // unit 0: LRF (Register File): VALID | UNIQUE_VALID
            (0x028, 0x3), // unit 1: CBU: VALID | UNIQUE_VALID
            (0x078, 0x3), // unit 3: L1TAG: VALID | UNIQUE_VALID
            (0x0a0, 0x3), // unit 4: SHM: VALID | UNIQUE_VALID
            (0x140, 0x1), // unit 8: LTC (L2): VALID
            (0x168, 0x1), // unit 9: DRAM (Device Memory): VALID
        ];
        apply_words(params, &WORDS);
        // Unit 9 (DRAM) starts at 9 * 0x28 = 0x168:
        //   +0x08 (0x170) = correctedTotalCounts (SBE)
        //   +0x18 (0x180) = uncorrectedTotalCounts (DBE)
        put(params, 0x170, dram_sbe as u32);
        put(params, 0x174, (dram_sbe >> 32) as u32);
        put(params, 0x180, dram_dbe as u32);
        put(params, 0x184, (dram_dbe >> 32) as u32);
    }
    status::OK
}

/// 0x2080b402 (`NV2080_CTRL_CMD_ECC_GET_DETAILED_ERROR_COUNTS`, 56 bytes).
#[inline(never)]
pub fn ecc_detailed_error_counts(ecc_enabled: bool, params: &mut [u8]) -> NvStatus {
    ecc_detailed_error_counts_with_dram(ecc_enabled, &[0; 16], &[0; 16], params)
}

/// 0x2080b402 with live per-partition BAR0 FBPA DRAM SBE/DBE counts.
///
/// Verified against `libnvidia-ml.so.580.178.04` (`0xd8e1e..0xd8ea7`):
/// - `+0x00`: `unit` (`9` = `NV2080_ECC_UNITS_DRAM`)
/// - `+0x04`: `location` (FBPA partition index `0..16`)
/// - `+0x08`: `sublocation` (subpartition index `0..2`; `per_fbpa_*` already sums both
///   subpartitions, so report it on `sublocation == 0` to prevent 2x double-counting)
/// - `+0x10`: `eccCounts.flags` (`0x1` for DRAM/LTC, `0x3` for SRAM units)
/// - `+0x18`: `eccCounts.correctedTotalCounts` (`u64`, SBE)
/// - `+0x20`: `eccCounts.correctedUniqueCounts` (`u64`)
/// - `+0x28`: `eccCounts.uncorrectedTotalCounts` (`u64`, DBE)
/// - `+0x30`: `eccCounts.uncorrectedUniqueCounts` (`u64`)
#[inline(never)]
pub fn ecc_detailed_error_counts_with_dram(
    ecc_enabled: bool,
    per_fbpa_sbe: &[u16; 16],
    per_fbpa_dbe: &[u16; 16],
    params: &mut [u8],
) -> NvStatus {
    if params.len() < 56 {
        return status::INVALID_PARAM_STRUCT;
    }
    let unit = get(params, 0);
    let loc = get(params, 4);
    let subloc = get(params, 8);
    zero_slice(params);
    put(params, 0, unit);
    put(params, 4, loc);
    put(params, 8, subloc);
    if ecc_enabled {
        let flags = if unit == 8 || unit == 9 { 0x1 } else { 0x3 };
        put(params, 0x10, flags);
        if unit == 9 && subloc == 0 && (loc as usize) < per_fbpa_sbe.len() {
            let sbe = u32::from(per_fbpa_sbe[loc as usize]);
            let dbe = u32::from(per_fbpa_dbe[loc as usize]);
            put(params, 0x18, sbe);
            put(params, 0x28, dbe);
        }
    }
    status::OK
}

/// 0xc3e10101 `_nv029277rm` (`NVC3E1_CTRL_CMD_FB_GET_ECC_COUNTS`, 1552 = 0x610 bytes).
/// Exact 580.178.04 layout verified from `libnvidia-ml.so.580.178.04` (`0xd833f..0xd83cf`):
/// zeroes all 1552 bytes, sets header `sliceCount=4`, `subPartitionCount=2`,
/// `partitionCount=16`, and populates DRAM entries at
/// `(5 + partition * 6 + subpartition) * 16` (`{ u64 uncorrected_dbe, u64 corrected_sbe }`).
#[inline(never)]
pub fn fb_ecc_get_errors_with_dram(
    ecc_enabled: bool,
    per_fbpa_sbe: &[u16; 16],
    per_fbpa_dbe: &[u16; 16],
    params: &mut [u8],
) -> NvStatus {
    if params.len() < 0x610 {
        return status::INVALID_PARAM_STRUCT;
    }
    zero_slice(params);
    put(params, 0x00, 4); // sliceCount
    put(params, 0x04, 2); // subPartitionCount
    put(params, 0x08, 16); // partitionCount
    put(params, 0x0c, 0); // flags
    if ecc_enabled {
        let mut part = 0usize;
        while part < 16 {
            let off = (5 + part * 6) * 16;
            if off + 16 <= params.len() {
                // +0x00 = uncorrected (DBE), +0x08 = corrected (SBE).
                put(params, off, u32::from(per_fbpa_dbe[part]));
                put(params, off + 8, u32::from(per_fbpa_sbe[part]));
            }
            part += 1;
        }
    }
    status::OK
}

/// 0x20800513 `_nv058657rm` (`NV2080_CTRL_CMD_THERMAL_SYSTEM_EXECUTE_V2`, 1432 bytes).
#[inline(never)]
pub fn thermal_system_execute_v2(temp_celsius: i32, params: &mut [u8]) -> NvStatus {
    if params.len() < 1432 {
        return status::INVALID_PARAM_STRUCT;
    }
    let count = get(params, 20) as usize;
    if count > 32 {
        return status::INVALID_ARGUMENT;
    }
    if get(params, 0) != 1 || get(params, 4) != 0 || get(params, 8) != 0x2c {
        return status::NOT_SUPPORTED;
    }
    let mut ok_count = get(params, 16);
    let temp_c = temp_celsius as u32;
    for i in 0..count {
        let base = 24 + 44 * i;
        put(params, base + 4, 0); // executed = 0
        let opcode = get(params, base + 8);
        let arg = get(params, base + 12);
        match opcode {
            0x100 | 0x500 => {
                put(params, base, 0);
                put(params, base + 4, 1);
                put(params, base + 12, 1); // 1 sensor (GPU)
                ok_count = ok_count.saturating_add(1);
            }
            0x101 | 0x510 if arg == 0 => {
                put(params, base, 0);
                put(params, base + 4, 1);
                put(params, base + 16, 1); // TARGET_GPU
                ok_count = ok_count.saturating_add(1);
            }
            0x540 if arg == 0 => {
                put(params, base, 0);
                put(params, base + 4, 1);
                put(params, base + 16, 0);
                put(params, base + 20, 127);
                ok_count = ok_count.saturating_add(1);
            }
            0x101 | 0x301 if arg == 1 => {
                if temp_celsius > 0 {
                    put(params, base, 0);
                    put(params, base + 4, 1);
                    put(params, base + 16, temp_c);
                    ok_count = ok_count.saturating_add(1);
                } else {
                    put(params, base, status::NOT_SUPPORTED.0);
                }
            }
            0x1500 if arg == 0 => {
                if temp_celsius > 0 {
                    put(params, base, 0);
                    put(params, base + 4, 1);
                    put(params, base + 16, temp_c);
                    ok_count = ok_count.saturating_add(1);
                } else {
                    put(params, base, status::NOT_SUPPORTED.0);
                }
            }
            _ => {}
        }
    }
    put(params, 16, ok_count);
    status::OK
}

const FAN_COOLER_TYPE_ACTIVE_PWM: u32 = 3;

/// `0x2080852e` `_nv057638rm` (`NV2080_CTRL_CMD_FAN_COOLER_GET_INFO`, 528 B on R580 / 1432 B on R620).
///
/// When live shared thermal PWM (`0x200d8`/`0x200dc`) is active, advertises cooler 0
/// (`NV2080_CTRL_FAN_COOLER_TYPE_ACTIVE_PWM = 3`) in `super.objMask` and `coolerMask`.
/// Headless boards (`live_fan_pwm_fxp16 == None`) retain a zero-filled `OK` reply.
#[inline(never)]
pub fn fan_cooler_get_info(live_fan_pwm_fxp16: Option<u32>, params: &mut [u8]) -> NvStatus {
    use crate::rmapi::r620_translate::{SIZE_580_FAN_COOLER_INFO, SIZE_620_FAN_COOLER_INFO};
    zero_slice(params);
    if live_fan_pwm_fxp16.is_none() {
        return status::OK;
    }
    if params.len() == SIZE_580_FAN_COOLER_INFO {
        put(params, 0x04, 1); // super.objMask
        put(params, 0x08, 1); // coolerMask
        put(params, 0x10, FAN_COOLER_TYPE_ACTIVE_PWM); // coolers[0].type
        status::OK
    } else if params.len() >= SIZE_620_FAN_COOLER_INFO {
        put(params, 0x00, 1); // R620 super header version/count
        put(params, 0x04, 1); // super.objMask
        put(params, 0x0c, 1); // coolerMask
        put(params, 0x14, 1);
        put(params, 0x18, FAN_COOLER_TYPE_ACTIVE_PWM);
        status::OK
    } else {
        status::INVALID_PARAM_STRUCT
    }
}

/// `0x2080852f` `_nv057639rm` (`NV2080_CTRL_CMD_FAN_COOLER_GET_STATUS`, 776 B on R580 / 844 B on R620).
///
/// Populates cooler 0 `levelCurrent` and `levelTarget` (`UFXP16_16` fraction `0..=0x10000`,
/// matching `libnvidia-ml.so.580.178.04` `0xbac89..0xbad00` / `0xbc850..0xbc8b2`) from live
/// `NV_THERM_PWM0`/`PWM1`. Returns `NOT_SUPPORTED` when no active PWM cooler is detected.
#[inline(never)]
pub fn fan_cooler_get_status(live_fan_pwm_fxp16: Option<u32>, params: &mut [u8]) -> NvStatus {
    use crate::rmapi::r620_translate::{SIZE_580_FAN_COOLER_STATUS, SIZE_620_FAN_COOLER_STATUS};
    let Some(fxp16) = live_fan_pwm_fxp16 else {
        return status::NOT_SUPPORTED;
    };
    if params.len() < SIZE_580_FAN_COOLER_STATUS {
        return status::INVALID_PARAM_STRUCT;
    }
    let mask = get(params, 4);
    if mask == 0 || (mask & !1) != 0 {
        return status::INVALID_ARGUMENT;
    }
    zero_slice(params);
    if params.len() == SIZE_580_FAN_COOLER_STATUS {
        put(params, 0x04, 1); // super.objMask
        put(params, 0x08, FAN_COOLER_TYPE_ACTIVE_PWM); // coolers[0].type
        put(params, 0x10, fxp16); // coolers[0].levelCurrent (UFXP16_16)
        put(params, 0x18, fxp16); // coolers[0].levelTarget (UFXP16_16)
        status::OK
    } else if params.len() >= SIZE_620_FAN_COOLER_STATUS {
        put(params, 0x00, 1);
        put(params, 0x04, 1);
        put(params, 0x0c, FAN_COOLER_TYPE_ACTIVE_PWM);
        put(params, 0x18, fxp16);
        put(params, 0x20, fxp16);
        status::OK
    } else {
        status::INVALID_PARAM_STRUCT
    }
}

/// 0x20808546 `_nv058647rm` -> `_nv016237rm` (`NV2080_CTRL_CMD_THERMAL_GENERIC_CTRL` /
/// thermal event temperature thresholds, 24 bytes).
#[inline(never)]
pub fn thermal_event_temp(params: &mut [u8]) -> NvStatus {
    if params.len() < 24 {
        return status::INVALID_PARAM_STRUCT;
    }
    let event_id = params[0];
    let (temp_fxp, factor_a, factor_b, flags) = match event_id {
        0x0a => (0x5a00, 0x20, 0x100, 0x7), // 90 C
        0x0c => (0x5900, 0x20, 0x100, 0x7), // 89 C
        0x0d => (0x5700, 0x80, 0x100, 0x7), // 87 C (GPU Slowdown Temp)
        0x12 | 0x13 => (0xfff8, 0x100, 0x100, 0x0),
        0x16 => (0x5a00, 0x1, 0x1, 0x7), // 90 C (GPU Shutdown Temp)
        _ => return status::NOT_SUPPORTED,
    };
    put(params, 0x04, temp_fxp);
    put(params, 0x0c, factor_a);
    put(params, 0x10, factor_b);
    params[0x14] = flags;
    status::OK
}

/// 0x2080852a `_nv058653rm` (`NV2080_CTRL_CMD_THERMAL_POLICY_GET_INFO`, 1784 bytes):
/// GPU Max Operating Temp (83 C = 0x5300) and Memory Max Operating Temp (85 C = 0x5500).
#[inline(never)]
pub fn thermal_policy_info(params: &mut [u8]) -> NvStatus {
    if params.len() < 1784 {
        return status::INVALID_PARAM_STRUCT;
    }
    zero_slice(params);
    const WORDS: [(usize, u32); 28] = [
        (0x00, 0xff),
        (0x04, 0x3),
        (0x08, 0x3),
        (0x10, 0x1ffff),
        (0x14, 0x1000_0001),
        (0x38, 0x4),
        (0x40, 0x5300), // GPU max operating 83 C
        (0x44, 0x5300),
        (0x48, 0x5300),
        (0x50, 0xff),
        (0x54, 0x1),
        (0x60, 0xff),
        (0x64, 0x1),
        (0x70, 0xff),
        (0x74, 0x1),
        (0x88, 0x1388),
        (0xa4, 0x1c04),
        (0xac, 0x5500), // Memory max operating 85 C
        (0xb0, 0x5500),
        (0xb4, 0x5500),
        (0xbc, 0xff),
        (0xc0, 0x1),
        (0xcc, 0xff),
        (0xd0, 0x1),
        (0xdc, 0xff),
        (0xe0, 0x1),
        (0xf4, 0x1388),
        (0x0c, 0x0),
    ];
    apply_words(params, &WORDS);
    status::OK
}

/// 0x2080852c `_nv058652rm` (`NV2080_CTRL_CMD_THERMAL_POLICY_GET_CONTROL`, 1440 bytes).
#[inline(never)]
pub fn thermal_policy_control(params: &mut [u8]) -> NvStatus {
    if params.len() < 1440 {
        return status::INVALID_PARAM_STRUCT;
    }
    zero_slice(params);
    const WORDS: [(usize, u32); 26] = [
        (0x00, 0xff),
        (0x04, 0x3),
        (0x08, 0x3),
        (0x0c, 0xff00),
        (0x10, 0xff00),
        (0x14, 0xff00),
        (0x18, 0xff00),
        (0x1c, 0xff00),
        (0x20, 0x4),
        (0x24, 0x5300),
        (0x2c, 0xc8),
        (0x5c, 0xffff_0103),
        (0x60, 0x452f8),
        (0x64, 0x5400),
        (0x68, 0x5300),
        (0x6c, 0x5200),
        (0x70, 0x5000),
        (0x78, 0x4),
        (0x7c, 0x5500),
        (0x84, 0x64),
        (0xb4, 0xffff_0103),
        (0xb8, 0x454f8),
        (0xbc, 0x5600),
        (0xc0, 0x5500),
        (0xc4, 0x5400),
        (0xc8, 0x5008),
    ];
    apply_words(params, &WORDS);
    status::OK
}

/// 0x20808536 `_nv058643rm` (`NV2080_CTRL_CMD_THERMAL_DEVICE_GET_INFO`, 1812 bytes).
#[inline(never)]
pub fn thermal_device_info(params: &mut [u8]) -> NvStatus {
    if params.len() < 1812 {
        return status::INVALID_PARAM_STRUCT;
    }
    zero_slice(params);
    const WORDS: [(usize, u32); 25] = [
        (0x000, 0x1),
        (0x004, 0xfa7f),
        (0x014, 0x1),
        (0x018, 0x100),
        (0x04c, 0x2),
        (0x084, 0x2),
        (0x088, 0x100),
        (0x0bc, 0x2),
        (0x0c0, 0x200),
        (0x0f4, 0x2),
        (0x0f8, 0x300),
        (0x12c, 0x2),
        (0x130, 0x400),
        (0x164, 0x2),
        (0x168, 0x500),
        (0x20c, 0x3),
        (0x27c, 0x10),
        (0x2b4, 0x10),
        (0x2b8, 0x100),
        (0x2ec, 0x10),
        (0x2f0, 0x200),
        (0x324, 0x10),
        (0x328, 0x300),
        (0x35c, 0x11),
        (0x008, 0x0),
    ];
    apply_words(params, &WORDS);
    status::OK
}

/// 0x2080853a `_nv058638rm` (`NV2080_CTRL_CMD_THERMAL_CHANNEL_GET_INFO`, 1456 bytes).
#[inline(never)]
pub fn thermal_channel_info(params: &mut [u8]) -> NvStatus {
    if params.len() < 1456 {
        return status::INVALID_PARAM_STRUCT;
    }
    zero_slice(params);
    // Expose channels 0 (GPU_AVG), 1 (GPU_MAX), and 28 (0x1c = Memory HBM2).
    const WORDS: [(usize, u32); 26] = [
        (0x000, 0x1),
        (0x004, 0x1000_0003), // channels 0, 1, 28
        (0x024, 0x1cff_0100), // priChIdx: GPU_AVG=0, GPU_MAX=1, BOARD=0xff, MEMORY=28
        (0x028, 0xff),
        // Channel 0 (GPU_AVG)
        (0x030, 0x1),
        (0x034, 0x1),
        (0x038, 0xffff_d800),
        (0x03c, 0x9600),
        (0x040, 0x1),
        (0x044, 0x100),
        (0x050, 0x00c1_0000),
        (0x054, 0x500),
        // Channel 1 (GPU_MAX)
        (0x05c, 0x101),
        (0x060, 0x1),
        (0x064, 0xffff_d800),
        (0x068, 0x9600),
        (0x06c, 0x1),
        (0x070, 0x100),
        (0x07c, 0x1_0000),
        (0x080, 0x600),
        // Channel 28 (0x1c = MEMORY HBM2)
        (0x500, 0x0001_0301),
        (0x504, 0x1),
        (0x50c, 0x7f00),
        (0x514, 0x100),
        (0x520, 0x00c0_0000),
        (0x524, 0xf),
    ];
    apply_words(params, &WORDS);
    status::OK
}

/// 0x2080853a on GP100 (Tesla P100): the GPU_AVG and GPU_MAX channels of the GV100 answer
/// without its memory channel. Stock 580.178.04 shows "Memory Current Temp" N/A on a Tesla
/// P100, whose VBIOS thermal channel table names no memory channel (header byte 7 = 0xff)
/// [O]. This driver has no memory temperature source on GP100 either: the channel status
/// copies the GPU temperature into every channel, so a memory channel would show the GPU
/// temperature as "Memory Current Temp".
#[inline(never)]
pub fn thermal_channel_info_gp100(params: &mut [u8]) -> NvStatus {
    let rc = thermal_channel_info(params);
    if rc != status::OK {
        return rc;
    }
    put(params, 0x004, 0x0000_0003); // channels 0, 1
    put(params, 0x024, 0xffff_0100); // priChIdx: GPU_AVG=0, GPU_MAX=1, BOARD/MEMORY=0xff
    for offset in (0x500..0x528).step_by(4) {
        put(params, offset, 0);
    }
    status::OK
}

/// 0x20808542 `_nv058650rm` (`NV2080_CTRL_CMD_THERMAL_GENERIC_CTRL` / event stats, 504 bytes).
#[inline(never)]
pub fn thermal_event_stats(params: &mut [u8]) -> NvStatus {
    if params.len() < 504 {
        return status::INVALID_PARAM_STRUCT;
    }
    zero_slice(params);
    put(params, 0, 0x00cc_3404);
    status::OK
}

/// 0x2080a014 `_nv058406rm` (`NV2080_CTRL_CMD_PERF_GET_PERF_DECREASE_INFO`, 12 bytes).
#[inline(never)]
pub fn perf_get_perf_decrease_info_a014(params: &mut [u8]) -> NvStatus {
    if params.len() < 12 {
        return status::INVALID_PARAM_STRUCT;
    }
    zero_slice(params);
    put(params, 4, 0x4);
    status::OK
}

/// 0x2080853b `_nv058639rm` (`NV2080_CTRL_CMD_THERMAL_CHANNEL_GET_STATUS`, 1832 bytes).
#[inline(never)]
pub fn thermal_channel_status(temp_celsius: i32, params: &mut [u8]) -> NvStatus {
    if params.len() < 1832 {
        return status::INVALID_PARAM_STRUCT;
    }
    if temp_celsius <= 0 {
        return status::NOT_SUPPORTED;
    }
    let req_mask = get(params, 4);
    zero_slice(params);
    put(params, 0, 0x1);
    put(params, 4, req_mask);
    let temp_fxp = (temp_celsius as u32) << 8;
    for ch in 0..32usize {
        if (req_mask & (1u32 << ch)) != 0 {
            let base = 0x28 + ch * 0x38;
            if base + 8 <= params.len() {
                put(params, base, 0x1); // valid
                put(params, base + 4, temp_fxp);
            }
        }
    }
    status::OK
}

/// 0x2080a080 `_nv058498rm` (`NV2080_CTRL_CMD_PERF_GET_CURRENT_CLOCKS_THROTTLE_REASONS`,
/// 52 bytes): GV100 supported mask with zero active throttle reasons.
#[inline(never)]
pub fn perf_current_clocks_throttle_reasons(params: &mut [u8]) -> NvStatus {
    if params.len() < 52 {
        return status::INVALID_PARAM_STRUCT;
    }
    zero_slice(params);
    const WORDS: [(usize, u32); 5] = [
        (0x00, 0xff),
        (0x04, 0x3f),
        (0x08, 0x20),
        (0x0c, 0x3f),
        (0x10, 0x3f),
    ];
    apply_words(params, &WORDS);
    status::OK
}

/// 0x2080a081 `_nv058499rm` (`NV2080_CTRL_CMD_PERF_GET_CLOCKS_THROTTLE_REASONS_COUNTERS`,
/// 1872 bytes): GV100 throttle reason counters (all 0 us).
#[inline(never)]
pub fn perf_clocks_throttle_reasons_counters(params: &mut [u8]) -> NvStatus {
    if params.len() < 1872 {
        return status::INVALID_PARAM_STRUCT;
    }
    let req_mask = get(params, 0xc);
    let mask = if req_mask != 0 { req_mask } else { 0x3f };
    zero_slice(params);
    put(params, 0x00, 0xff);
    put(params, 0x04, 0x3f);
    put(params, 0x08, 0x20);
    put(params, 0x0c, mask);
    put(params, 0x10, 0x1000_0000); // non-zero timestamp_lo
    put(params, 0x14, 0x0000_0001); // timestamp_hi
    status::OK
}

/// 0x2080a618 `_nv058593rm` (`NV2080_CTRL_CMD_PMGR_PWR_POLICY_GET_INFO`, 8620 bytes):
/// GV100-SXM2-32GB power policy info (Min=150W, Default=300W, Max=300W).
#[inline(never)]
pub fn pmgr_pwr_policy_info(params: &mut [u8]) -> NvStatus {
    if params.len() < 8620 {
        return status::INVALID_PARAM_STRUCT;
    }
    zero_slice(params);
    const WORDS: [(usize, u32); 59] = [
        (0x0000, 0x130),
        (0x0004, 0x8013),
        (0x0008, 0x8001),
        (0x0010, 0x12),
        (0x0028, 0x00ff_ff04),
        (0x002c, 0x14),
        (0x0030, 0x0014_0014),
        (0x0034, 0x32),
        (0x0038, 0x1),
        (0x0044, 0xffff_04ff),
        (0x0048, 0xffff_ff0f),
        (0x004c, 0xffff_ffff),
        (0x0050, 0xffff_ffff),
        (0x0054, 0x00ff_ffff),
        (0x0058, 0x30),
        (0x005c, 0x10b),
        (0x0060, 0x11170),
        (0x0064, 0x4c_4f28),
        (0x0068, 0x4c_4f28),
        (0x006c, 0xffff_ffff),
        (0x0070, 0xffff_ffff),
        (0x0074, 0xffff_ffff),
        (0x0088, 0x00ff_0000),
        (0x008c, 0x0001_0001),
        (0x0090, 0xffff),
        (0x0130, 0x1),
        (0x013c, 0x30),
        (0x0140, 0x703),
        (0x0144, 0x1),
        (0x0148, 0xf_4628),
        (0x014c, 0xf_4628),
        (0x0150, 0xffff_ffff),
        (0x0154, 0xffff_ffff),
        (0x0158, 0xffff_ffff),
        (0x0164, 0x1_0000),
        (0x0214, 0x1),
        (0x03e8, 0x30),
        (0x03ec, 0x3),
        (0x03f0, 0x249f0), // 150,000 mW (Min Power Limit)
        (0x03f4, 0x493e0), // 300,000 mW (Default Power Limit)
        (0x03f8, 0x493e0), // 300,000 mW (Max Power Limit)
        (0x03fc, 0xffff_ffff),
        (0x0400, 0xffff_ffff),
        (0x0404, 0xffff_ffff),
        (0x04c0, 0x1),
        (0x0db4, 0x30),
        (0x0db8, 0x10b),
        (0x0dbc, 0x1),
        (0x0dc0, 0x4c_4f28),
        (0x0dc4, 0x4c_4f28),
        (0x0dc8, 0xffff_ffff),
        (0x0dcc, 0xffff_ffff),
        (0x0dd0, 0xffff_ffff),
        (0x0de4, 0x00ff_0001),
        (0x0de8, 0x0001_0001),
        (0x0dec, 0xffff),
        (0x0e8c, 0x1),
        (0x1cd8, 0x3),
        (0x217c, 0x7fff_ffff),
    ];
    apply_words(params, &WORDS);
    put(params, 0x1ce0, 0x1000_0000);
    put(params, 0x1d00, 0x100);
    put(params, 0x1d04, 0x1000_0000);
    put(params, 0x215c, 0xff);
    put(params, 0x2164, 0xff);
    put(params, 0x216c, 0xff);
    put(params, 0x2174, 0xff);
    status::OK
}

/// 0x2080a612 `_nv058589rm` (`NV2080_CTRL_CMD_PMGR_PWR_MONITOR_GET_INFO`, 11680 bytes).
#[inline(never)]
pub fn pmgr_pwr_monitor_info(params: &mut [u8]) -> NvStatus {
    if params.len() < 11680 {
        return status::INVALID_PARAM_STRUCT;
    }
    zero_slice(params);
    const WORDS: [(usize, u32); 22] = [
        (0x0000, 0x1),
        (0x0008, 0x83),
        (0x000c, 0x1),
        (0x0010, 0xffff_ff00),
        (0x0014, 0x00ff_ffff),
        (0x0018, 0x64),
        (0x001c, 0xf503),
        (0x0028, 0x1000),
        (0x0034, 0x1000),
        (0x0038, 0xfa),
        (0x0158, 0x103),
        (0x0164, 0x1000),
        (0x0170, 0x1000),
        (0x0178, 0x600),
        (0x08c0, 0xf101),
        (0x08cc, 0x1000),
        (0x08d8, 0x1000),
        (0x08e0, 0x6_0500),
        (0x279c, 0x60),
        (0x2890, 0x100),
        (0x2898, 0xffff_f000),
        (0x28c8, 0x1000),
    ];
    apply_words(params, &WORDS);
    status::OK
}

/// 0x2080a613 `_nv058590rm` (`NV2080_CTRL_CMD_PMGR_PWR_MONITOR_GET_STATUS`, 16916 bytes):
/// Reports live V100-SXM2-32GB board power draw in milliwatts.
#[inline(never)]
pub fn pmgr_pwr_monitor_status_with_mw(power_mw: u32, params: &mut [u8]) -> NvStatus {
    if params.len() < 16916 {
        return status::INVALID_PARAM_STRUCT;
    }
    zero_slice(params);
    const WORDS: [(usize, u32); 26] = [
        (0x000, 0xff),
        (0x004, 0x83),
        (0x008, 0x9a4c), // 39,500 mW totalGpuPowermW
        (0x00c, 0x303),
        (0x010, 0x9a4c),
        (0x014, 0xc8a),
        (0x018, 0xbb_8000),
        (0x01c, 0x3a65),
        (0x024, 0x9a4c),
        (0x028, 0xc8a),
        (0x02c, 0xbb_8000),
        (0x030, 0x3a65),
        (0x038, 0xeade_57e0),
        (0x03c, 0x18eb_7fc7),
        (0x210, 0x303),
        (0x214, 0x8fd6),
        (0x218, 0xbfc8),
        (0x21c, 0xb_71b0),
        (0x220, 0x3604),
        (0x228, 0x8fd6),
        (0x22c, 0xbfc8),
        (0x230, 0xb_71b0),
        (0x234, 0x3604),
        (0xe28, 0x101),
        (0xe2c, 0xa3e),
        (0xe38, 0x455),
    ];
    apply_words(params, &WORDS);
    if power_mw == 0 {
        return status::NOT_SUPPORTED;
    }
    put(params, 0x008, power_mw);
    put(params, 0x010, power_mw);
    put(params, 0x024, power_mw);
    status::OK
}

/// 0x2080a613 with default 39.50 W idle fallback.
#[inline(never)]
pub fn pmgr_pwr_monitor_status(params: &mut [u8]) -> NvStatus {
    pmgr_pwr_monitor_status_with_mw(39_500, params)
}

pub const PMGR_PWR_LIMIT_MIN_MW: u32 = 150_000;
pub const PMGR_PWR_LIMIT_DEFAULT_MW: u32 = 300_000;
pub const PMGR_PWR_LIMIT_MAX_MW: u32 = 300_000;

/// Power policy envelope in milliwatts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PwrLimits {
    pub min_mw: u32,
    pub default_mw: u32,
    pub max_mw: u32,
}

impl PwrLimits {
    /// A usable envelope: a nonzero minimum and `min <= default <= max`.
    pub const fn is_ordered(&self) -> bool {
        self.min_mw != 0 && self.min_mw <= self.default_mw && self.default_mw <= self.max_mw
    }

    /// The limit that follows `current` into this envelope: the envelope's default when `keep_default` (no
    /// operator override was set), otherwise `current` clamped to `[min, max]`.
    pub const fn retarget(&self, current: u32, keep_default: bool) -> u32 {
        if keep_default {
            self.default_mw
        } else if current < self.min_mw {
            self.min_mw
        } else if current > self.max_mw {
            self.max_mw
        } else {
            current
        }
    }
}

pub const GV100_PWR_LIMITS: PwrLimits = PwrLimits {
    min_mw: PMGR_PWR_LIMIT_MIN_MW,
    default_mw: PMGR_PWR_LIMIT_DEFAULT_MW,
    max_mw: PMGR_PWR_LIMIT_MAX_MW,
};

/// Xavier nvpmodel default (`MODE_15W`) power budget in mW.
const GV11B_PWR_DEFAULT_MW: u32 = 15_000;

/// Tegra194 Jetson AGX Xavier (`GV11B`) SoC power envelope: bounds come from the
/// `gv11b_dvfs` module envelope, the default is the 15 W nvpmodel mode.
pub const GV11B_PWR_LIMITS: PwrLimits = PwrLimits {
    min_mw: crate::gpu::gv11b_dvfs::GV11B_POWER_MIN_MW,
    default_mw: GV11B_PWR_DEFAULT_MW,
    max_mw: crate::gpu::gv11b_dvfs::GV11B_POWER_MAX_MW,
};

/// `PMC_BOOT_0` architecture / implementation of Tegra194 `GV11B`.
const GV11B_ARCH: u32 = 0x150;
const GV11B_IMPL: u32 = 0xb;

/// True when `[arch, imp, rev]` identifies Tegra194 `GV11B`.
const fn is_gv11b_arch(arch: [u32; 3]) -> bool {
    arch[0] == GV11B_ARCH && arch[1] == GV11B_IMPL
}

/// Returns the power policy envelope for `[arch, imp, rev]`.
pub const fn pwr_limits_for_arch(arch: [u32; 3]) -> PwrLimits {
    if is_gv11b_arch(arch) {
        GV11B_PWR_LIMITS
    } else {
        GV100_PWR_LIMITS
    }
}

/// Tesla P100 PCIe 16 GB (`GP100`, 10de:15f8) board envelope: min 125 W, default and max
/// 250 W, as stock 580.178.04 reports on that board [O]. Stored and reported only: nothing
/// under this driver enforces a power limit on GP100.
pub const GP100_PCIE_16GB_PWR_LIMITS: PwrLimits = PwrLimits {
    min_mw: 125_000,
    default_mw: 250_000,
    max_mw: 250_000,
};

/// Tesla V100 PCIe 16 GB (`10de:1db4`) and 32 GB (`10de:1db6`) fallback board envelope:
/// min 100 W, default and max 250 W, matching stock 580.178.04 VBIOS `PWR_POLICY` [O].
/// Used when VBIOS `PWR_POLICY` has not been captured (offline tests or without PROM read).
pub const GV100_PCIE_PWR_LIMITS: PwrLimits = PwrLimits {
    min_mw: 100_000,
    default_mw: 250_000,
    max_mw: 250_000,
};

/// Returns the fallback power policy envelope for `[arch, imp, rev]` and the PCI
/// device/vendor word when VBIOS `PWR_POLICY` limits have not been loaded.
pub const fn pwr_limits_for_board(arch: [u32; 3], pci_device_id: u32) -> PwrLimits {
    let dev = pci_device_id >> 16;
    if arch[0] == 0x130 && arch[1] == 0 && dev == 0x15f8 {
        GP100_PCIE_16GB_PWR_LIMITS
    } else if arch[0] == 0x140 && arch[1] == 0 && matches!(dev, 0x1db4 | 0x1db6) {
        GV100_PCIE_PWR_LIMITS
    } else {
        pwr_limits_for_arch(arch)
    }
}

/// Architecture-aware `0x2080a618` (`NV2080_CTRL_CMD_PMGR_PWR_POLICY_GET_INFO`, 8620 bytes).
#[inline(never)]
pub fn pmgr_pwr_policy_info_for_limits(limits: PwrLimits, params: &mut [u8]) -> NvStatus {
    let st = pmgr_pwr_policy_info(params);
    if st == status::OK {
        put(params, 0x03f0, limits.min_mw);
        put(params, 0x03f4, limits.default_mw);
        put(params, 0x03f8, limits.max_mw);
    }
    st
}

/// Architecture-aware `0x2080e61e` (`NV2080_CTRL_CMD_PMGR_PWR_POLICY_IDX_LIMIT_ARB_INPUT_SET`).
#[inline(never)]
pub fn pmgr_pwr_policy_limit_arb_input_set_for_limits(
    limits: PwrLimits,
    limit_mw_slot: &mut u32,
    params: &mut [u8],
) -> NvStatus {
    if params.len() < 12 {
        return status::INVALID_PARAM_STRUCT;
    }
    let policy_idx = params[0];
    let client_idx = params[1];
    if policy_idx > 0x12 {
        return status::NOT_SUPPORTED;
    }
    let req_mw = get(params, 4);
    if req_mw == 0xffff_ffff && client_idx != 0xfe {
        *limit_mw_slot = limits.default_mw;
        return status::OK;
    }
    if !(limits.min_mw..=limits.max_mw).contains(&req_mw) {
        return status::INVALID_ARGUMENT;
    }
    *limit_mw_slot = req_mw;
    status::OK
}

/// 0x2080e61e `_nv058597rm` (`NV2080_CTRL_CMD_PMGR_PWR_POLICY_IDX_LIMIT_ARB_INPUT_SET`,
/// 12 bytes): validates policy index (`<= 0x12`), client index, and `[min, max]` mW bounds
/// (or `0xffff_ffff` reset when `client_idx != 0xfe`) and updates `limit_mw_slot`.
#[inline(never)]
pub fn pmgr_pwr_policy_limit_arb_input_set(limit_mw_slot: &mut u32, params: &mut [u8]) -> NvStatus {
    pmgr_pwr_policy_limit_arb_input_set_for_limits(GV100_PWR_LIMITS, limit_mw_slot, params)
}

/// Wire size of `0x2080e0af` (`_nv058436rm`, `NV2080_CTRL_CMD_PERF_LIMITS_SET_STATUS_V2`):
/// 8-byte header (`numLimits`, `flags`) + 256 × 316-byte (`0x13c`) limit entries.
pub const PERF_LIMITS_SET_STATUS_V2_SIZE: usize = 80_904;
const PERF_LIMITS_SET_STATUS_V2_MAX_LIMITS: u32 = 0xff;
pub const PERF_LIMIT_ENTRY_STRIDE: usize = 0x13c;
/// `NV2080_CTRL_PERF_LIMIT_CLIENT_LOCKED_CLOCKS_MAX` (`nvidia-smi -lgc` / `-rgc`, 580.178.04).
pub const PERF_LIMIT_CLIENT_LOCKED_CLOCKS_MAX: u32 = 0x76;
/// `NV2080_CTRL_PERF_LIMIT_CLIENT_LOCKED_CLOCKS_MIN` (`nvidia-smi -lgc` / `-rgc`, 580.178.04).
pub const PERF_LIMIT_CLIENT_LOCKED_CLOCKS_MIN: u32 = 0x79;
pub const PERF_LIMIT_INPUT_TYPE_DISABLED: u32 = 0;
pub const PERF_LIMIT_INPUT_TYPE_PSTATE: u32 = 1;
pub const PERF_LIMIT_INPUT_TYPE_FREQ: u32 = 2;
pub const PERF_LIMIT_INPUT_TYPE_VPSTATE: u32 = 3;
pub const PERF_LIMIT_INPUT_TYPE_VOLTAGE: u32 = 4;
pub const PERF_LIMIT_INPUT_TYPE_VPSTATE_IDX: u32 = 5;
pub const PERF_LIMIT_INPUT_TYPE_FREQ_TUPLE: u32 = 6;
/// `NV2080_CTRL_CLK_DOMAIN_GPC2CLK` bitmask used in `input.data.freq.clkDomain`.
pub const CLK_DOMAIN_GPC2CLK: u32 = 0x1;

/// `0x2080e0af` `_nv058436rm` (`NV2080_CTRL_CMD_PERF_LIMITS_SET_STATUS_V2`, 80,904 bytes):
/// parses `numLimits` (`0..=255`) and `0x13c`-byte limit records derived from 580.178.04
/// `nv-kernel.o_binary` (`0x86f220..0x86f731`) and live `nvidia-smi -lgc` / `-rgc` captures.
///
/// Updates `locked` atomically only if every recognized entry in the batch validates and the
/// resulting `(min_khz, max_khz)` pair is ordered (`min <= max`). Unrecognized `limitId`
/// entries are skipped without error, matching `_nv058436rm` (`0x86f2d4 -> 0x86f448`).
#[inline(never)]
pub fn perf_limits_set_status_v2(
    locked: &mut crate::gpu::gv100_p0_boost::LockedGpcRange,
    params: &mut [u8],
) -> NvStatus {
    if params.len() < PERF_LIMITS_SET_STATUS_V2_SIZE {
        return status::INVALID_PARAM_STRUCT;
    }
    let num_limits = get(params, 0);
    if num_limits > PERF_LIMITS_SET_STATUS_V2_MAX_LIMITS {
        return status::INVALID_ARGUMENT;
    }
    if num_limits == 0 {
        return status::OK;
    }
    let mut next = *locked;
    let mut i = 0usize;
    while i < num_limits as usize {
        let off = 8 + i * PERF_LIMIT_ENTRY_STRIDE;
        let limit_id = get(params, off);
        let input_type = get(params, off + 4);
        let is_min = match limit_id {
            PERF_LIMIT_CLIENT_LOCKED_CLOCKS_MIN => true,
            PERF_LIMIT_CLIENT_LOCKED_CLOCKS_MAX => false,
            _ => {
                // `_nv058436rm` skips unrecognized limit IDs (`_nv014896rm != 0 -> 0x86f448`).
                i += 1;
                continue;
            }
        };
        match input_type {
            PERF_LIMIT_INPUT_TYPE_DISABLED => {
                if is_min {
                    next.min_khz = None;
                } else {
                    next.max_khz = None;
                }
            }
            PERF_LIMIT_INPUT_TYPE_FREQ => {
                let freq_khz = get(params, off + 0x0c);
                let clk_domain = get(params, off + 0x10);
                if clk_domain != CLK_DOMAIN_GPC2CLK {
                    return status::INVALID_ARGUMENT;
                }
                if is_min {
                    next.min_khz = Some(freq_khz);
                } else {
                    next.max_khz = Some(freq_khz);
                }
            }
            PERF_LIMIT_INPUT_TYPE_PSTATE => {
                // `_nv058436rm` rejects `point > 4` at `0x86f4fc -> 0x86f658`.
                if get(params, off + 0x10) > 4 {
                    return status::INVALID_ARGUMENT;
                }
                return status::NOT_SUPPORTED;
            }
            PERF_LIMIT_INPUT_TYPE_VPSTATE
            | PERF_LIMIT_INPUT_TYPE_VOLTAGE
            | PERF_LIMIT_INPUT_TYPE_VPSTATE_IDX
            | PERF_LIMIT_INPUT_TYPE_FREQ_TUPLE => {
                return status::NOT_SUPPORTED;
            }
            _ => return status::INVALID_ARGUMENT,
        }
        i += 1;
    }
    if let Some(max_khz) = next.max_khz {
        // Active P0 operation cannot drop below `MIN_SAFE_GPC_NDIV` (555 MHz); reject ceilings
        // that cannot be enforced under load rather than acknowledging an unenforceable ceiling.
        if max_khz
            < crate::gpu::gv100_p0_boost::ndiv_to_khz(crate::gpu::gv100_p0_boost::MIN_SAFE_GPC_NDIV)
        {
            return status::INVALID_ARGUMENT;
        }
    }
    if let (Some(min_khz), Some(max_khz)) = (next.min_khz, next.max_khz) {
        if min_khz > max_khz {
            return status::INVALID_ARGUMENT;
        }
    }
    *locked = next;
    status::OK
}

#[inline(never)]
fn resolved_limit_mw(limit_mw: u32, default_mw: u32) -> u32 {
    if limit_mw == 0 {
        default_mw
    } else {
        limit_mw
    }
}

/// Architecture-aware `0x2080a61d` (`NV2080_CTRL_CMD_PMGR_PWR_POLICY_IDX_LIMIT_ARB_INPUT_GET`).
#[inline(never)]
pub fn pmgr_pwr_policy_limit_arb_input_get_for_limits(
    limits: PwrLimits,
    limit_mw: u32,
    params: &mut [u8],
) -> NvStatus {
    if params.len() < 12 {
        return status::INVALID_PARAM_STRUCT;
    }
    put(params, 4, resolved_limit_mw(limit_mw, limits.default_mw));
    status::OK
}

/// 0x2080a61d `_nv058596rm` (`NV2080_CTRL_CMD_PMGR_PWR_POLICY_IDX_LIMIT_ARB_INPUT_GET`,
/// 12 bytes): returns the active arbitrated input limit in mW.
#[inline(never)]
pub fn pmgr_pwr_policy_limit_arb_input_get_mw(limit_mw: u32, params: &mut [u8]) -> NvStatus {
    pmgr_pwr_policy_limit_arb_input_get_for_limits(GV100_PWR_LIMITS, limit_mw, params)
}

/// 0x2080a61d with default 300,000 mW limit.
#[inline(never)]
pub fn pmgr_pwr_policy_limit_arb_input_get(params: &mut [u8]) -> NvStatus {
    pmgr_pwr_policy_limit_arb_input_get_mw(PMGR_PWR_LIMIT_DEFAULT_MW, params)
}

/// Architecture-aware `0x2080a61f` (`NV2080_CTRL_CMD_PMGR_PWR_POLICY_IDX_LIMIT_ARB_OUTPUT_GET`).
#[inline(never)]
pub fn pmgr_pwr_policy_limit_get_for_limits(
    limits: PwrLimits,
    limit_mw: u32,
    params: &mut [u8],
) -> NvStatus {
    if params.len() < 8 {
        return status::INVALID_PARAM_STRUCT;
    }
    put(params, 4, resolved_limit_mw(limit_mw, limits.default_mw));
    status::OK
}

/// 0x2080a61f `_nv058598rm` (`NV2080_CTRL_CMD_PMGR_PWR_POLICY_IDX_LIMIT_ARB_OUTPUT_GET`,
/// 8 bytes): returns the active power policy limit in mW.
#[inline(never)]
pub fn pmgr_pwr_policy_limit_get_mw(limit_mw: u32, params: &mut [u8]) -> NvStatus {
    pmgr_pwr_policy_limit_get_for_limits(GV100_PWR_LIMITS, limit_mw, params)
}

/// 0x2080a61f with default 300,000 mW limit.
#[inline(never)]
pub fn pmgr_pwr_policy_limit_get(params: &mut [u8]) -> NvStatus {
    pmgr_pwr_policy_limit_get_mw(PMGR_PWR_LIMIT_DEFAULT_MW, params)
}

/// Architecture-aware `0x2080a61a` (`NV2080_CTRL_CMD_PMGR_PWR_POLICY_GET_CONTROL`).
#[inline(never)]
pub fn pmgr_pwr_policy_control_for_limits(
    limits: PwrLimits,
    limit_mw: u32,
    params: &mut [u8],
) -> NvStatus {
    if params.len() < 4432 {
        return status::INVALID_PARAM_STRUCT;
    }
    let mask = get(params, 0x10);
    zero_slice(params);
    put(params, 0x0c, 0xff);
    put(params, 0x10, if mask != 0 { mask } else { 0x10 });
    put(params, 0x204, 0x3);
    put(
        params,
        0x208,
        resolved_limit_mw(limit_mw, limits.default_mw),
    );
    status::OK
}

/// 0x2080a61a `_nv058592rm` (`NV2080_CTRL_CMD_PMGR_PWR_POLICY_GET_CONTROL`, 4432 bytes).
#[inline(never)]
pub fn pmgr_pwr_policy_control_mw(limit_mw: u32, params: &mut [u8]) -> NvStatus {
    pmgr_pwr_policy_control_for_limits(GV100_PWR_LIMITS, limit_mw, params)
}

/// 0x2080a61a with default 300,000 mW limit.
#[inline(never)]
pub fn pmgr_pwr_policy_control(params: &mut [u8]) -> NvStatus {
    pmgr_pwr_policy_control_mw(PMGR_PWR_LIMIT_DEFAULT_MW, params)
}

/// 0x2080a0a7 `_nv058503rm` (`NV2080_CTRL_CMD_PERF_PSTATES_GET_INFO`, 14988 bytes):
/// GV100-SXM2-32GB P0 clock ranges (Graphics max 1530 MHz, Memory 877 MHz, Video 1372 MHz).
#[inline(never)]
pub fn perf_pstates_info(params: &mut [u8]) -> NvStatus {
    if params.len() < 14988 {
        return status::INVALID_PARAM_STRUCT;
    }
    zero_slice(params);
    const WORDS: [(usize, u32); 72] = [
        (0x000, 0x4),
        (0x004, 0x8),
        (0x008, 0x30),
        (0x588, 0x3),
        (0x58c, 0x1),
        (0x590, 0x480),
        (0x594, 0x3_ff00),
        (0x598, 0xffff_0000),
        (0x59c, 0x5),
        (0x5a0, 0x2_0f58), // GPCCLK min 135 MHz
        (0x5a4, 0x2_0f58),
        (0x5a8, 0x17_5890), // GPCCLK max 1530 MHz
        (0x5ac, 0x17_5890),
        (0x5b0, 0x8_77f8),
        (0x5b4, 0x8_77f8),
        (0x5b8, 0x6),
        (0x5bc, 0x8_77f8),
        (0x5c0, 0x8_77f8),
        (0x5c4, 0x16_1458),
        (0x5c8, 0x16_1458),
        (0x5cc, 0x8_77f8),
        (0x5d0, 0x8_77f8),
        (0x5d4, 0x5),
        (0x5d8, 0xd_61c8), // MCLK 877 MHz
        (0x5dc, 0xd_61c8),
        (0x5e0, 0xd_61c8),
        (0x5e4, 0xd_61c8),
        (0x5e8, 0xd_61c8),
        (0x5ec, 0xd_61c8),
        (0x5f0, 0x6),
        (0x5f4, 0x8_77f8),
        (0x5f8, 0x8_77f8),
        (0x5fc, 0x15_9f28),
        (0x600, 0x15_9f28),
        (0x604, 0x8_77f8),
        (0x608, 0x8_77f8),
        (0x60c, 0x6),
        (0x610, 0x8_3d60),
        (0x614, 0x8_3d60),
        (0x618, 0x8_3d60),
        (0x61c, 0x8_3d60),
        (0x620, 0x8_3d60),
        (0x624, 0x8_3d60),
        (0x628, 0x6),
        (0x62c, 0x8_77f8),
        (0x630, 0x8_77f8),
        (0x634, 0x14_ef60), // NVDCLK / Video max 1372 MHz
        (0x638, 0x14_ef60),
        (0x63c, 0x8_77f8),
        (0x640, 0x8_77f8),
        (0x644, 0x3),
        (0x648, 0x8_3d60),
        (0x64c, 0x8_3d60),
        (0x650, 0x8_3d60),
        (0x654, 0x8_3d60),
        (0x658, 0x8_3d60),
        (0x65c, 0x8_3d60),
        (0x660, 0x5),
        (0x664, 0xc_5c10),
        (0x668, 0xc_5c10),
        (0x66c, 0xc_5c10),
        (0x670, 0xc_5c10),
        (0x674, 0xc_5c10),
        (0x678, 0xc_5c10),
        (0x67c, 0x3),
        (0x680, 0x3),
        (0x684, 0x3),
        (0x688, 0x3),
        (0x68c, 0x3),
        (0x690, 0x3),
        (0x694, 0x3),
        (0x698, 0x3),
    ];
    apply_words(params, &WORDS);
    status::OK
}

/// 0x2080a0a8 `_nv058504rm` (`NV2080_CTRL_CMD_PERF_PSTATES_GET_STATUS`, 19724 bytes).
#[inline(never)]
pub fn perf_pstates_status(params: &mut [u8]) -> NvStatus {
    if params.len() < 19724 {
        return status::INVALID_PARAM_STRUCT;
    }
    zero_slice(params);
    const WORDS: [(usize, u32); 67] = [
        (0x000, 0x4),
        (0x004, 0x8),
        (0x008, 0x30),
        (0x744, 0x303),
        (0x74c, 0x5),
        (0x750, 0x2_0f58),
        (0x754, 0x2_0f58),
        (0x758, 0x17_5890), // 1530 MHz
        (0x75c, 0x17_5890),
        (0x760, 0x8_77f8),
        (0x764, 0x8_77f8),
        (0x768, 0x6),
        (0x76c, 0x8_77f8),
        (0x770, 0x8_77f8),
        (0x774, 0x16_1458),
        (0x778, 0x16_1458),
        (0x77c, 0x8_77f8),
        (0x780, 0x8_77f8),
        (0x784, 0x5),
        (0x788, 0xd_61c8), // 877 MHz
        (0x78c, 0xd_61c8),
        (0x790, 0xd_61c8),
        (0x794, 0xd_61c8),
        (0x798, 0xd_61c8),
        (0x79c, 0xd_61c8),
        (0x7a0, 0x6),
        (0x7a4, 0x8_77f8),
        (0x7a8, 0x8_77f8),
        (0x7ac, 0x15_9f28),
        (0x7b0, 0x15_9f28),
        (0x7b4, 0x8_77f8),
        (0x7b8, 0x8_77f8),
        (0x7bc, 0x6),
        (0x7c0, 0x8_3d60),
        (0x7c4, 0x8_3d60),
        (0x7c8, 0x8_3d60),
        (0x7cc, 0x8_3d60),
        (0x7d0, 0x8_3d60),
        (0x7d4, 0x8_3d60),
        (0x7d8, 0x6),
        (0x7dc, 0x8_77f8),
        (0x7e0, 0x8_77f8),
        (0x7e4, 0x14_ef60), // 1372 MHz
        (0x7e8, 0x14_ef60),
        (0x7ec, 0x8_77f8),
        (0x7f0, 0x8_77f8),
        (0x7f4, 0x3),
        (0x7f8, 0x8_3d60),
        (0x800, 0x8_3d60),
        (0x808, 0x8_3d60),
        (0x810, 0x5),
        (0x814, 0xc_5c10),
        (0x818, 0xc_5c10),
        (0x81c, 0xc_5c10),
        (0x820, 0xc_5c10),
        (0x824, 0xc_5c10),
        (0x828, 0xc_5c10),
        (0x82c, 0x3),
        (0x830, 0x3),
        (0x838, 0x3),
        (0x840, 0x3),
        (0x848, 0x3),
        (0x00c, 0x0),
        (0x010, 0x0),
        (0x014, 0x0),
        (0x018, 0x0),
        (0x01c, 0x0),
    ];
    apply_words(params, &WORDS);
    status::OK
}

/// 0x20809019 `_nv057530rm` (`NV2080_CTRL_CMD_CLK_CLK_DOMAINS_GET_INFO`, 10800 bytes).
#[inline(never)]
pub fn clk_domains_info(params: &mut [u8]) -> NvStatus {
    if params.len() < 10800 {
        return status::INVALID_PARAM_STRUCT;
    }
    zero_slice(params);
    const WORDS: [(usize, u32); 67] = [
        (0x000, 0xff),
        (0x004, 0x3ff),
        (0x008, 0x331),
        (0x00c, 0x38_007f),
        (0x010, 0x3c_0037),
        (0x014, 0x38_0037),
        (0x018, 0x85),
        (0x01c, 0x5),
        (0x024, 0x3e8),
        (0x028, 0xffff_0000),
        (0x030, 0x1_0505),
        (0x034, 0x1),
        (0x038, 0x3f),
        (0x03c, 0x1),
        (0x048, 0x1),
        (0x04c, 0x404),
        (0x060, 0x101),
        (0x068, 0x2a),
        (0x180, 0x1_0606),
        (0x184, 0x2),
        (0x18c, 0xffff_ffff),
        (0x190, 0xff00),
        (0x198, 0x1),
        (0x19c, 0x808),
        (0x1b0, 0x202),
        (0x2d0, 0x505),
        (0x2d4, 0x10),
        (0x2dc, 0x4),
        (0x2e0, 0x100),
        (0x2e8, 0x1),
        (0x2ec, 0x303),
        (0x300, 0xff03),
        (0x420, 0x1_0606),
        (0x424, 0x4),
        (0x42c, 0xffff_ffff),
        (0x430, 0xff00),
        (0x438, 0x1),
        (0x43c, 0x909),
        (0x450, 0x404),
        (0x570, 0x606),
        (0x574, 0x8),
        (0x57c, 0xffff_ffff),
        (0x580, 0xff00),
        (0x588, 0x1),
        (0x58c, 0x705),
        (0x5a0, 0xff05),
        (0x5a4, 0x700),
        (0x6c0, 0x1_0606),
        (0x6c4, 0x10_0000),
        (0x6cc, 0xffff_ffff),
        (0x6d0, 0xff00),
        (0x6d8, 0x1),
        (0x6dc, 0xa0a),
        (0x6f0, 0x606),
        (0x810, 0x303),
        (0x814, 0x8_0000),
        (0x81c, 0xffff_ffff),
        (0x820, 0x021c_ff00),
        (0x960, 0x505),
        (0x964, 0x40),
        (0x96c, 0xffff_ffff),
        (0x970, 0xff00),
        (0x978, 0x1),
        (0x97c, 0x200),
        (0x990, 0xff07),
        (0x998, 0x10),
        (0xab0, 0x303),
    ];
    apply_words(params, &WORDS);
    put(params, 0xab4, 0x20_0000);
    put(params, 0xabc, 0xffff_ffff);
    put(params, 0xac0, 0x3_ff00);
    put(params, 0xc00, 0x1_0303);
    put(params, 0xc04, 0x20);
    put(params, 0xc0c, 0xffff_ffff);
    put(params, 0xc10, 0xff00);
    status::OK
}

/// 0x2080a0a4 `_nv058555rm` (`NV2080_CTRL_CMD_PERF_VPSTATES_GET_INFO`, 67396 bytes):
/// GV100-SXM2-32GB VPStates (Applications Clocks 1290/877 MHz, Boost 1530 MHz).
#[inline(never)]
pub fn perf_vpstates_info(params: &mut [u8]) -> NvStatus {
    if params.len() < 67396 {
        return status::INVALID_PARAM_STRUCT;
    }
    zero_slice(params);
    const WORDS: [(usize, u32); 34] = [
        (0x000, 0x3),
        (0x004, 0x3ff),
        (0x024, 0x30),
        (0x028, 0xa),
        (0x02c, 0xffff_ffff),
        (0x030, 0xffff_ffff),
        (0x034, 0xffff_ffff),
        (0x038, 0x0904_ffff),
        (0x03c, 0x0103_0002),
        (0x040, 0xffff_ffff),
        (0x044, 0xffff_ffff),
        // VPState 0: Rated TDP / Default Applications Clocks (1290 MHz / 877 MHz)
        (0x04c, 0x303),
        (0x050, 0x050a_0000),
        (0x054, 0x050a_050a),
        (0x058, 0x050a),
        (0x060, 0x036d_0000),
        (0x064, 0x036d_036d),
        (0x068, 0x036d),
        // VPState 1: Boost (1530 MHz)
        (0x154, 0x303),
        (0x158, 0x05fa_0000),
        (0x15c, 0x05fa_05fa),
        (0x160, 0x05fa),
        // VPState 2: Rated TDP copy (1290 MHz)
        (0x25c, 0x303),
        (0x260, 0x050a_0000),
        (0x264, 0x050a_050a),
        (0x268, 0x050a),
        // VPState 3: Max Customer Boost (1530 MHz)
        (0x364, 0x303),
        (0x368, 0x05fa_0000),
        (0x36c, 0x05fa_05fa),
        (0x370, 0x05fa),
        // VPState 4..9 markers
        (0x46c, 0x303),
        (0x574, 0x303),
        (0x67c, 0x303),
        (0x784, 0x303),
    ];
    apply_words(params, &WORDS);
    put(params, 0x88c, 0x303);
    put(params, 0x994, 0x303);
    status::OK
}

/// 0x2080a0a6 `_nv058554rm` (`NV2080_CTRL_CMD_PERF_VPSTATES_GET_CONTROL`, 34720 bytes).
#[inline(never)]
pub fn perf_vpstates_control(params: &mut [u8]) -> NvStatus {
    if params.len() < 34720 {
        return status::INVALID_PARAM_STRUCT;
    }
    let default_flag = get(params, 0x24);
    zero_slice(params);
    put(params, 0x00, if default_flag != 0 { 0xff } else { 0x3 });
    put(params, 0x04, 0x3ff);
    put(params, 0x24, default_flag);
    const WORDS: [(usize, u32); 20] = [
        // VPState 0: 1290 MHz / 877 MHz
        (0x028, 0x303),
        (0x02c, 0x050a_0000),
        (0x030, 0x050a),
        (0x034, 0x036d_0000),
        (0x038, 0x036d),
        // VPState 1: 1530 MHz
        (0x0b0, 0x303),
        (0x0b4, 0x05fa_0000),
        (0x0b8, 0x05fa),
        // VPState 2: 1290 MHz
        (0x138, 0x303),
        (0x13c, 0x050a_0000),
        (0x140, 0x050a),
        // VPState 3: 1530 MHz
        (0x1c0, 0x303),
        (0x1c4, 0x05fa_0000),
        (0x1c8, 0x05fa),
        (0x248, 0x303),
        (0x2d0, 0x303),
        (0x358, 0x303),
        (0x3e0, 0x303),
        (0x468, 0x303),
        (0x4f0, 0x303),
    ];
    apply_words(params, &WORDS);
    status::OK
}

/// 0x2080a060 `_nv058420rm` (`NV2080_CTRL_CMD_PERF_GET_PSTATES20_DATA` /
/// boost clock info, 28 bytes).
#[inline(never)]
pub fn perf_pstates20_boost(params: &mut [u8]) -> NvStatus {
    if params.len() < 28 {
        return status::INVALID_PARAM_STRUCT;
    }
    zero_slice(params);
    const WORDS: [(usize, u32); 6] = [
        (0x00, 0x27),
        (0x04, 0x1),
        (0x08, 0x1_0e00),
        (0x0c, 0xa),
        (0x10, 0x38_0037),
        (0x18, 0x11),
    ];
    apply_words(params, &WORDS);
    status::OK
}

/// GP100 (Tesla P100 PCIe 16 GB, 10de:15f8): the clock tables behind nvidia-smi's
/// Applications, Default Applications, Max and Max Customer Boost Clocks, as stock 580.178.04
/// answers them on two such boards (the same on both and on every call) [O]. NVML finds a
/// clock domain's entry in `0x2080a0a7` / `0x2080a0a8` and its slot in the vpstates
/// (`0x2080a0a4` / `0x2080a0a6`) by the domain's position in `0x20809019`, and scales the
/// value by the public domain's percentage (`0x20809064`: GPC2CLK and SYS2CLK at 50 %). The
/// domains are the legacy `NV2080_CTRL_CLK_DOMAIN_*` bits (nvgpu `include/nvgpu/pmu/clk/clk.h`).
/// Stock's answers are recorded up to 16 KiB; past that they are taken as zero.
///
/// `0x20809019` (10800 bytes): stock's words. Ten domains (mask 0x39f050 at 0x0c, ALL 0x2df030
/// and PROGRAMMABLE 0x29f000 at 0x10 / 0x14), one 0x150-byte entry each from 0x30, the domain
/// at entry + 4: GPC2CLK, XBAR2CLK, LTC2CLK, MCLK, SYS2CLK, HUB2CLK, NVDCLK, PWRCLK, DISPCLK,
/// PCIEGENCLK.
#[rustfmt::skip]
const GP100_CLK_DOMAINS_WORDS: [(usize, u32); 71] = [
    (0x000, 0xff), (0x004, 0x3ff), (0x008, 0x131), (0x00c, 0x39_f050), (0x010, 0x2d_f030),
    (0x014, 0x29_f000), (0x018, 0x101), (0x01c, 0x9), (0x024, 0x3e8), (0x028, 0xffff_0000),
    (0x030, 0x1_0505), (0x034, 0x1000), (0x038, 0x3f), (0x03c, 0x1), (0x048, 0x3),
    (0x04c, 0x404), (0x060, 0x101), (0x068, 0x16),
    (0x180, 0x1_0606), (0x184, 0x4000), (0x18c, 0xffff_ffff), (0x190, 0xff00), (0x198, 0x3),
    (0x19c, 0x909), (0x1b0, 0x202),
    (0x2d0, 0x1_0606), (0x2d4, 0x2000), (0x2dc, 0xffff_ffff), (0x2e0, 0xff00), (0x2e8, 0x3),
    (0x2ec, 0xa0a), (0x300, 0x303),
    (0x420, 0x303), (0x424, 0x10), (0x42c, 0x4), (0x430, 0x2cb_0100),
    (0x570, 0x1_0606), (0x574, 0x8000), (0x57c, 0xffff_ffff), (0x580, 0xff00), (0x588, 0x3),
    (0x58c, 0xb0b), (0x5a0, 0x505),
    (0x6c0, 0x606), (0x6c4, 0x1_0000), (0x6cc, 0xffff_ffff), (0x6d0, 0xff00), (0x6d8, 0x3),
    (0x6dc, 0x805), (0x6f0, 0xff06), (0x6f4, 0x800),
    (0x810, 0x303), (0x814, 0x10_0000), (0x81c, 0xffff_ffff), (0x820, 0x258_ff00),
    (0x960, 0x303), (0x964, 0x8_0000), (0x96c, 0xffff_ffff), (0x970, 0x21c_ff00),
    (0xab0, 0x505), (0xab4, 0x40), (0xabc, 0xffff_ffff), (0xac0, 0xff00), (0xac8, 0x3),
    (0xacc, 0x300), (0xae0, 0xff07), (0xae8, 0x20),
    (0xc00, 0x303), (0xc04, 0x20_0000), (0xc0c, 0xffff_ffff), (0xc10, 0x3_ff00),
];

/// `0x20809019` on GP100.
#[inline(never)]
pub fn clk_domains_info_gp100(params: &mut [u8]) -> NvStatus {
    if params.len() < 10800 {
        return status::INVALID_PARAM_STRUCT;
    }
    zero_slice(params);
    apply_words(params, &GP100_CLK_DOMAINS_WORDS);
    status::OK
}

/// The P0 clocks of `0x2080a0a7` / `0x2080a0a8` on GP100, one entry per `0x20809019` domain in
/// its order: flags (3 fixed, 5 or 6 a range), min, max, nominal (kHz), and the second maximum
/// of the status answer. GPC2CLK's and SYS2CLK's maximum 2657000 at 50 % is the Max Clocks
/// graphics / SM / video 1328 MHz, MCLK's 715000 the memory 715 MHz. PCIEGENCLK's "clock" is
/// the link generation.
#[rustfmt::skip]
const GP100_P0_CLOCKS: [(u32, [u32; 3], u32); 10] = [
    (5, [810_000, 2_657_000, 810_000], 2_657_000),     // GPC2CLK
    (6, [1_544_000, 2_657_000, 1_544_000], 2_607_000), // XBAR2CLK
    (6, [1_544_000, 2_657_000, 1_544_000], 2_556_000), // LTC2CLK
    (3, [715_000; 3], 715_000),                        // MCLK
    (6, [1_670_000, 2_657_000, 1_670_000], 2_379_000), // SYS2CLK
    (6, [810_000, 1_296_000, 810_000], 1_296_000),     // HUB2CLK
    (3, [600_000; 3], 600_000),                        // NVDCLK
    (3, [540_000; 3], 540_000),                        // PWRCLK
    (5, [648_000, 1_080_000, 810_000], 1_080_000),     // DISPCLK
    (3, [3; 3], 3),                                    // PCIEGENCLK
];

/// `0x2080a0a7` on GP100 (14988 bytes): the header GV100's answer has too (one P-state, P0),
/// then per domain from 0x59c (stride 0x1c) flags and min, max, nominal, each twice.
#[inline(never)]
pub fn perf_pstates_info_gp100(params: &mut [u8]) -> NvStatus {
    if params.len() < 14988 {
        return status::INVALID_PARAM_STRUCT;
    }
    zero_slice(params);
    const HEADER: [(usize, u32); 8] = [
        (0x000, 0x4),
        (0x004, 0x8),
        (0x008, 0x30),
        (0x588, 0x3),
        (0x58c, 0x1),
        (0x590, 0x480),
        (0x594, 0x3_ff00),
        (0x598, 0xffff_0000),
    ];
    apply_words(params, &HEADER);
    for (index, &(flags, khz, _)) in GP100_P0_CLOCKS.iter().enumerate() {
        let entry = 0x59c + index * 0x1c;
        put(params, entry, flags);
        for (k, &value) in khz.iter().enumerate() {
            put(params, entry + 4 + 8 * k, value);
            put(params, entry + 8 + 8 * k, value);
        }
    }
    status::OK
}

/// `0x2080a0a8` on GP100 (19724 bytes): as `perf_pstates_info_gp100` from 0x74c, the second
/// of each pair 0 for a fixed clock and the status maximum for a range's maximum.
#[inline(never)]
pub fn perf_pstates_status_gp100(params: &mut [u8]) -> NvStatus {
    if params.len() < 19724 {
        return status::INVALID_PARAM_STRUCT;
    }
    zero_slice(params);
    apply_words(
        params,
        &[(0x000, 0x4), (0x004, 0x8), (0x008, 0x30), (0x744, 0x303)],
    );
    for (index, &(flags, khz, status_max)) in GP100_P0_CLOCKS.iter().enumerate() {
        let entry = 0x74c + index * 0x1c;
        let range = flags != 3;
        let seconds = [khz[0], status_max, khz[2]];
        put(params, entry, flags);
        for (k, (&first, &second)) in khz.iter().zip(&seconds).enumerate() {
            put(params, entry + 4 + 8 * k, first);
            put(params, entry + 8 + 8 * k, if range { second } else { 0 });
        }
    }
    status::OK
}

/// The seven vpstates of `0x2080a0a4` / `0x2080a0a6` on GP100: per vpstate, per slot (the
/// first six `0x20809019` domains: GPC2CLK, XBAR2CLK, LTC2CLK, MCLK, SYS2CLK, HUB2CLK), the
/// four u16 values of the info answer (MHz; the control carries the first two). Vpstate 0 is
/// the (default) applications clock, 2379 / 715 shown as 1189 / 715 MHz; vpstates 2 and 3
/// (the boost entries of the info header) 2657, shown as 1328 MHz.
#[rustfmt::skip]
const GP100_VPSTATES: [[[u16; 4]; 6]; 7] = {
    const Z: [u16; 4] = [0; 4];
    const B: [u16; 4] = [1544, 1088, 1544, 1544];
    const S: [u16; 4] = [1670, 1215, 1670, 1670];
    [
        [[2379; 4], Z, Z, [715; 4], Z, Z],
        [[2379; 4], Z, Z, Z, Z, Z],
        [[2657; 4], Z, Z, Z, Z, Z],
        [[2657; 4], Z, Z, Z, Z, Z],
        [Z, [810; 4], [810; 4], [715; 4], [810; 4], [810; 4]],
        [Z, B, B, [715; 4], S, [1080; 4]],
        [Z, B, B, [715; 4], S, [1296; 4]],
    ]
};

fn put16(buf: &mut [u8], offset: usize, value: u16) {
    buf[offset] = value as u8;
    buf[offset + 1] = (value >> 8) as u8;
}

/// `0x2080a0a4` on GP100 (67396 bytes): version 3, mask 0x7f, stock's header words (counts and
/// the vpstate index of each named vpstate, 0xff none), then from 0x4c (stride 0x108) per
/// vpstate 0x0303 and from byte 6 eight bytes per slot.
#[inline(never)]
pub fn perf_vpstates_info_gp100(params: &mut [u8]) -> NvStatus {
    if params.len() < 67396 {
        return status::INVALID_PARAM_STRUCT;
    }
    zero_slice(params);
    #[rustfmt::skip]
    const HEADER: [(usize, u32); 11] = [
        (0x00, 0x3), (0x04, 0x7f), (0x24, 0x30), (0x28, 0xa), (0x2c, 0xffff_ffff),
        (0x30, 0xffff_ffff), (0x34, 0xffff_ffff), (0x38, 0x0604_ffff), (0x3c, 0x0302_0001),
        (0x40, 0xffff_ffff), (0x44, 0xffff_ffff),
    ];
    apply_words(params, &HEADER);
    for (index, slots) in GP100_VPSTATES.iter().enumerate() {
        let entry = 0x4c + index * 0x108;
        put16(params, entry, 0x0303);
        for (slot, values) in slots.iter().enumerate() {
            for (k, &mhz) in values.iter().enumerate() {
                put16(params, entry + 6 + 8 * slot + 2 * k, mhz);
            }
        }
    }
    status::OK
}

/// `0x2080a0a6` on GP100 (34720 bytes): version 3 (0xff with the input's default flag at
/// 0x24 set, the flag kept), mask 0x7f, then from 0x28 (stride 0x88) per vpstate 0x0303 and
/// from byte 6 the first two values of each slot. Nothing sets an applications clock here, so
/// both answers carry the default.
#[inline(never)]
pub fn perf_vpstates_control_gp100(params: &mut [u8]) -> NvStatus {
    if params.len() < 34720 {
        return status::INVALID_PARAM_STRUCT;
    }
    let default_flag = get(params, 0x24);
    zero_slice(params);
    put(params, 0x00, if default_flag == 1 { 0xff } else { 0x3 });
    put(params, 0x04, 0x7f);
    if default_flag == 1 {
        put(params, 0x24, 1);
    }
    for (index, slots) in GP100_VPSTATES.iter().enumerate() {
        let entry = 0x28 + index * 0x88;
        put16(params, entry, 0x0303);
        for (slot, values) in slots.iter().enumerate() {
            put16(params, entry + 6 + 4 * slot, values[0]);
            put16(params, entry + 8 + 4 * slot, values[1]);
        }
    }
    status::OK
}

/// Extracts live GPU temperature in degrees C from a successful
/// `0x2080_0513` (`NV2080_CTRL_CMD_THERMAL_SYSTEM_EXECUTE_V2`) reply.
pub fn parse_thermal_system_execute_v2_temp_c(params: &[u8]) -> Option<u32> {
    if params.len() < 1432 || get(params, 0) != 1 || get(params, 8) != 0x2c {
        return None;
    }
    let count = (get(params, 20) as usize).min(32);
    for i in 0..count {
        let base = 24 + 44 * i;
        if get(params, base) != 0 || get(params, base + 4) == 0 {
            continue;
        }
        let opcode = get(params, base + 8);
        let arg = get(params, base + 12);
        // 0x1500 = NV2080_CTRL_THERMAL_SYSTEM_GET_CURRENT_TEMP_OPCODE (arg 0 = GPU sensor).
        // Do not match 0x101 (GET_INFO_TARGET_TYPE) or 0x301 (GET_INFO_PROVIDER_TYPE).
        if opcode == 0x1500 && arg == 0 {
            let temp = get(params, base + 16);
            if (1..=150).contains(&temp) {
                return Some(temp);
            }
        }
    }
    None
}

/// Extracts `(event_id, temp_c)` from a successful
/// `0x2080_8546` (`NV2080_CTRL_CMD_THERMAL_GENERIC_CTRL` event threshold) reply.
pub fn parse_thermal_event_temp_c(params: &[u8]) -> Option<(u8, u32)> {
    if params.len() < 24 {
        return None;
    }
    let event_id = params[0];
    let temp_c = (get(params, 4) as i32) >> 8;
    if (1..=150).contains(&temp_c) {
        Some((event_id, temp_c as u32))
    } else {
        None
    }
}

/// Extracts `totalGpuPowermW` from a successful
/// `0x2080_a613` (`NV2080_CTRL_CMD_PMGR_PWR_MONITOR_GET_STATUS`) reply.
pub fn parse_pmgr_pwr_monitor_mw(params: &[u8]) -> Option<u32> {
    if params.len() < 16 {
        return None;
    }
    let mw = get(params, 0x008);
    if (100..=1_500_000).contains(&mw) {
        Some(mw)
    } else {
        None
    }
}

/// Extracts the active power policy limit in mW from a successful
/// `0x2080_a61f` (`NV2080_CTRL_CMD_PMGR_PWR_POLICY_IDX_LIMIT_ARB_OUTPUT_GET`) reply.
pub fn parse_pmgr_pwr_limit_mw(params: &[u8]) -> Option<u32> {
    if params.len() < 8 {
        return None;
    }
    let mw = get(params, 0x004);
    if (1_000..=1_500_000).contains(&mw) {
        Some(mw)
    } else {
        None
    }
}

/// Extracts `(gpc_khz, mclk_khz)` from a successful
/// `0x2080_9004` (`NV2080_CTRL_CMD_CLK_GET_INFO_V2`) reply.
pub fn parse_clk_info_v2_khz(params: &[u8]) -> (Option<u32>, Option<u32>) {
    if params.len() < 8 {
        return (None, None);
    }
    let count = (get(params, 4) as usize).min(31);
    if 8 + count * 48 > params.len() {
        return (None, None);
    }
    let mut gpc = None;
    let mut mclk = None;
    for i in 0..count {
        let base = 8 + i * 48;
        let dom = get(params, base + 4);
        let freq = get(params, base + 8);
        if freq == 0 {
            continue;
        }
        match dom {
            0x0000_0001 => gpc = Some(freq),
            0x0000_0010 => mclk = Some(freq),
            _ => {}
        }
    }
    (gpc, mclk)
}

/// Extracts `(gpu_util_pct, mem_util_pct)` from a successful
/// `0x2080_a097` (`NV2080_CTRL_CMD_PERF_GET_UTILIZATION_V2`) reply.
pub fn parse_perf_util_v2_pct(params: &[u8]) -> (Option<u32>, Option<u32>) {
    if params.len() < 1168 || (get(params, 0x488) == 0 && get(params, 0x48c) == 0) {
        return (None, None);
    }
    let num_domains = (get(params, 0) as usize).min(32);
    let mut gpu = None;
    let mut mem = None;
    for i in 0..num_domains {
        let dom = get(params, 4 + 16 * i);
        let pct = get(params, 8 + 16 * i).min(100);
        match dom {
            0x1 => gpu = Some(pct),
            0x10 => mem = Some(pct),
            _ => {}
        }
    }
    (gpu, mem)
}

/// Fallback semantic PMGR policy indices to try via GSP-RM when `params[0] == 0x01`
/// (legacy RTP index hardcoded by `nvmlDevice{Set,Get}PowerManagementLimit`) returns
/// `NV_ERR_NOT_SUPPORTED` (`0x56`) on laptop/Ada VBIOS boards whose TGP policy lives at
/// `0x08` (`policyIdxs[2]`) or `0x03` (`policyIdxMap[3]`).
pub fn gsp_pmgr_legacy_policy_remap_candidates(
    cmd: u32,
    params_len: usize,
    req_policy_idx: u8,
    tgp_policy_idx: Option<u8>,
) -> [Option<u8>; 3] {
    let is_idx_limit_arb = cmd == 0x2080_e61e || cmd == 0x2080_a61d;
    if !is_idx_limit_arb || params_len < 12 || req_policy_idx != 0x01 {
        return [None; 3];
    }
    let mut out = [None; 3];
    let mut n = 0usize;
    for cand in [tgp_policy_idx.unwrap_or(0xff), 0x08, 0x03] {
        if cand == 0x01 || cand >= 0x13 {
            continue;
        }
        let mut seen = false;
        let mut i = 0;
        while i < n {
            if out[i] == Some(cand) {
                seen = true;
            }
            i += 1;
        }
        if !seen {
            out[n] = Some(cand);
            n += 1;
        }
    }
    out
}

/// Clock (kHz) of virtual P-state `0x400` on a Maxwell VBIOS, which ships Virtual P-state
/// Table 1.0 (`0x10`) that `read_prom_vbios_p0_clocks` never reads. A caller with a fallible
/// page source runs this separately: a failed fetch here must not discard the other clocks.
/// A P-state 5.0 board returns `None` whatever its table says.
#[inline(never)]
pub fn read_prom_vbios_vpstate_v10_boost_khz(mut rd32: impl FnMut(u64) -> u32) -> Option<u32> {
    let tables = prom_perf_tables(&mut rd32)?;
    let pstate50 = adjust_prom_ptr(
        tables.perf_table_raw,
        tables.image0_end,
        tables.expansion_delta,
    )
    .is_some_and(|pptr| prom_u8(&mut rd32, pptr) == 0x50);
    if pstate50 {
        return None;
    }
    prom_vpstate_v10_boost_khz(
        &mut rd32,
        tables.vpstate_raw,
        tables.image0_end,
        tables.expansion_delta,
    )
}

/// Puts a Virtual P-state 1.0 boost clock into the record; without one the record is unchanged.
pub fn with_vpstate_v10_boost(
    clocks: Option<VbiosP0Clocks>,
    boost_gpc_khz: Option<u32>,
) -> Option<VbiosP0Clocks> {
    let Some(boost_gpc_khz) = boost_gpc_khz else {
        return clocks;
    };
    let mut merged = clocks.unwrap_or(VbiosP0Clocks {
        base_gpc_khz: 0,
        boost_gpc_khz: 0,
        cuda_max_gpc_khz: 0,
        p0_mclk_khz: 0,
    });
    merged.boost_gpc_khz = boost_gpc_khz;
    Some(merged)
}

/// All VBIOS clock decoders through one reader, for sources that cannot fail (BAR0).
pub fn read_prom_vbios_clocks(mut rd32: impl FnMut(u64) -> u32) -> Option<VbiosP0Clocks> {
    let clocks = read_prom_vbios_p0_clocks(&mut rd32);
    let clocks = with_factory_oc(clocks, read_prom_vbios_factory_oc(&mut rd32));
    with_vpstate_v10_boost(clocks, read_prom_vbios_vpstate_v10_boost_khz(&mut rd32))
}

/// VBIOS Voltage Device Table 5.0 (`BIT 'P'` slot `0x0c`, regulator mode `3` = PWM)
/// parameters verified against 580.178.04 `_nv000251rm` (`6b5d1b1w`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VbiosVoltPwmV50 {
    pub min_uv: u32,
    pub max_uv: u32,
    pub base_uv: i32,
    pub offset_scale_uv: i32,
}

impl VbiosVoltPwmV50 {
    /// Reads live core voltage (uV) from `NV_THERM_VID0_PWM` (`0x2_0340`, period bits `[11:0]`)
    /// and `NV_THERM_VID1_PWM` (`0x2_0344`, duty bits `[11:0]`), matching 580.178.04
    /// `_nv059252rm` (`edx == 4`) and `_nv000251rm` (`0x2a7630..0x2a7669`).
    #[inline(never)]
    pub fn live_volt_uv(&self, mut rd32: impl FnMut(u64) -> u32) -> Option<u32> {
        let raw_period = rd32(0x2_0340);
        let raw_duty = rd32(0x2_0344);
        if (raw_period >> 20) == 0xbad
            || raw_period == u32::MAX
            || (raw_duty >> 20) == 0xbad
            || raw_duty == u32::MAX
        {
            return None;
        }
        let period = raw_period & 0x0fff;
        let duty = raw_duty & 0x0fff;
        if period == 0 || duty > period {
            return None;
        }
        // `_nv000251rm` `0x2a7662..0x2a7669`: negative `offset_scale_uv` inverts raw duty.
        let eff_duty = if self.offset_scale_uv < 0 {
            period - duty
        } else {
            duty
        };
        let delta = (i64::from(eff_duty) * i64::from(self.offset_scale_uv)) / i64::from(period);
        let uv = i64::from(self.base_uv).checked_add(delta)?;
        if uv < i64::from(self.min_uv) || uv > i64::from(self.max_uv) {
            return None;
        }
        let uv = u32::try_from(uv).ok()?;
        (500_000..=1_500_000).contains(&uv).then_some(uv)
    }
}

/// Sign-extends the 22-bit signed voltage field in Voltage Device Table 5.0
/// (`_nv000251rm` `0x2a74f3..0x2a7506`: `shl $10; sar $31; shl $22; or (raw & 0xffffff)`).
#[inline(always)]
const fn sign_extend_volt_v50_22(raw: u32) -> i32 {
    let sign = (((raw << 10) as i32) >> 31) as u32;
    ((raw & 0x00ff_ffff) | (sign << 22)) as i32
}

/// Reads Maxwell/Kepler VBIOS Voltage Device Table 5.0 (`BIT 'P'` slot `0x0c`,
/// header version `0x50`, format `6b5d1b1w`, mode `3` = PWM) through 32-bit BAR0 reads
/// with no stack ROM buffer.
#[inline(never)]
pub fn read_prom_vbios_volt_pwm_v50(mut rd32: impl FnMut(u64) -> u32) -> Option<VbiosVoltPwmV50> {
    const TOKEN_PERF: u8 = 0x50;
    const VOLT_DEV_SLOT: u32 = 0x0c;
    const HEADER_MIN_BYTES: u32 = 26;
    const REGULATOR_MODE_PWM: u8 = 3;

    let (bit_off, hdr_sz, tok_sz, tok_cnt) = prom_bit_scan(&mut rd32, true)?;
    let (image0_end, expansion_delta) = prom_expansion_rom_delta(&mut rd32);
    let mut i = 0u32;
    while i < tok_cnt {
        let p = bit_off + hdr_sz + i * tok_sz;
        i += 1;
        if prom_u8(&mut rd32, p) != TOKEN_PERF || prom_u8(&mut rd32, p + 1) != 2 {
            continue;
        }
        let size = u32::from(prom_u16(&mut rd32, p + 2));
        let Some(dptr) = adjust_prom_ptr(
            prom_bit_token_pointer(&mut rd32, p, tok_sz),
            image0_end,
            expansion_delta,
        ) else {
            continue;
        };
        if size > PROM_BYTES - dptr || size < VOLT_DEV_SLOT + 4 {
            continue;
        }
        let raw_ptr = prom_u32(&mut rd32, dptr + VOLT_DEV_SLOT);
        let ptr = adjust_prom_ptr(raw_ptr, image0_end, expansion_delta)?;
        if ptr.checked_add(HEADER_MIN_BYTES)? > PROM_BYTES {
            return None;
        }
        let ver = prom_u8(&mut rd32, ptr);
        let hsz = u32::from(prom_u8(&mut rd32, ptr + 1));
        if ver != 0x50 || hsz < HEADER_MIN_BYTES || ptr.checked_add(hsz)? > PROM_BYTES {
            return None;
        }
        let mode = prom_u8(&mut rd32, ptr + 4) & 0x0f;
        if mode != REGULATOR_MODE_PWM {
            return None;
        }
        let min_uv = prom_u32(&mut rd32, ptr + 10) & 0x001f_ffff;
        let max_uv = prom_u32(&mut rd32, ptr + 14) & 0x001f_ffff;
        let base_uv = sign_extend_volt_v50_22(prom_u32(&mut rd32, ptr + 18));
        let offset_scale_uv = sign_extend_volt_v50_22(prom_u32(&mut rd32, ptr + 22));
        if min_uv < 400_000 || max_uv > 1_600_000 || min_uv > max_uv || offset_scale_uv == 0 {
            return None;
        }
        return Some(VbiosVoltPwmV50 {
            min_uv,
            max_uv,
            base_uv,
            offset_scale_uv,
        });
    }
    None
}

/// Reads the Total GPU Power (TGP) policy envelope `(min_mw, default_mw, max_mw)` from
/// PROM VBIOS Power Policy Table 3.x (`BIT 'P'` slot `0x2c`, header `+0x0a` = `tgpPolicyIdx`,
/// entry `+2/+6/+10` = `limitMin` / `limitRated` / `limitMax` in mW — matching
/// `gpu::gv100_pmu_tables::pwr_policy_tgp_limits`).
#[inline(never)]
pub fn read_prom_vbios_pwr_limits(mut rd32: impl FnMut(u64) -> u32) -> Option<PwrLimits> {
    const TOKEN_PERF: u8 = 0x50;
    const PWR_POLICY_SLOT: u32 = 0x2c;

    let (bit_off, hdr_sz, tok_sz, tok_cnt) = prom_bit_header_checked(&mut rd32)?;
    let (image0_end, expansion_delta) = prom_expansion_rom_delta(&mut rd32);

    let mut pwr_policy_raw = 0u32;
    let mut i = 0u32;
    while i < tok_cnt {
        let p = bit_off + hdr_sz + i * tok_sz;
        i += 1;
        if prom_u8(&mut rd32, p) != TOKEN_PERF || prom_u8(&mut rd32, p + 1) != 2 {
            continue;
        }
        let tsize = u32::from(prom_u16(&mut rd32, p + 2));
        let Some(dptr) = adjust_prom_ptr(
            prom_bit_token_pointer(&mut rd32, p, tok_sz),
            image0_end,
            expansion_delta,
        ) else {
            continue;
        };
        if tsize > PROM_BYTES - dptr || tsize < PWR_POLICY_SLOT + 4 {
            continue;
        }
        pwr_policy_raw = prom_u32(&mut rd32, dptr + PWR_POLICY_SLOT);
    }

    let ptr = adjust_prom_ptr(pwr_policy_raw, image0_end, expansion_delta)?;
    if ptr.checked_add(4)? > PROM_BYTES {
        return None;
    }
    let ver = prom_u8(&mut rd32, ptr);
    if !(0x30..0x40).contains(&ver) {
        return None;
    }
    let hdr_sz = u32::from(prom_u8(&mut rd32, ptr + 1));
    let ent_sz = u32::from(prom_u8(&mut rd32, ptr + 2));
    let ent_cnt = u32::from(prom_u8(&mut rd32, ptr + 3));
    if hdr_sz <= 0x0a
        || ent_sz < 14
        || ent_cnt == 0
        || ent_cnt > 32
        || ptr.checked_add(hdr_sz)? > PROM_BYTES
    {
        return None;
    }
    let tgp_idx = u32::from(prom_u8(&mut rd32, ptr + 0x0a));
    if tgp_idx >= ent_cnt {
        return None;
    }
    let entry = ptr
        .checked_add(hdr_sz)?
        .checked_add(tgp_idx.checked_mul(ent_sz)?)?;
    if entry.checked_add(14)? > PROM_BYTES {
        return None;
    }
    let limits = PwrLimits {
        min_mw: prom_u32(&mut rd32, entry + 2),
        default_mw: prom_u32(&mut rd32, entry + 6),
        max_mw: prom_u32(&mut rd32, entry + 10),
    };
    (limits.is_ordered() && limits.max_mw <= 1_000_000).then_some(limits)
}

/// VBIOS-discovered TI INA3221 board power monitor coordinates (`BIT 'P'` slot `0x28`
/// Power Sensors v2.0 + `DCB+0x12` I2C Devices + `DCB+0x04` I2C Port table), verified
/// against 580.178.04 `_nv013039rm` (`1b5d`, type `0x4e`) and `_nv053413rm` (`bUseFx8_8`).
///
/// `shunts_fxp8_8` stores each channel's shunt resistance normalized to UFXP8.8 milliohms
/// (`1/256 mOhm`, e.g., `0x0500` = `5.0 mOhm`, `0x0100` = `1.0 mOhm`, `0` = disabled).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VbiosIna3221 {
    pub port: u8,
    pub addr_7bit: u8,
    pub shunts_fxp8_8: [u16; 3],
}

/// Reads the primary TI INA3221 power monitor's PMGR I2C port, 7-bit address, and
/// per-channel shunt resistances (mOhm) from VBIOS PROM tables through 32-bit BAR0
/// reads with no stack ROM buffer.
#[inline(never)]
pub fn read_prom_vbios_ina3221(mut rd32: impl FnMut(u64) -> u32) -> Option<VbiosIna3221> {
    const TOKEN_PERF: u8 = 0x50;
    const PWR_SENSORS_SLOT: u32 = 0x28;
    const DCB_SIGNATURE: u32 = 0x4edc_bdcb;
    const PWR_DEV_CLASS_I2C: u8 = 0x01;
    const I2C_DEV_TYPE_INA3221: u8 = 0x4e;

    let (bit_off, hdr_sz, tok_sz, tok_cnt) = prom_bit_scan(&mut rd32, true)?;
    let (image0_end, expansion_delta) = prom_expansion_rom_delta(&mut rd32);

    // 1. Locate DCB 4.x header (`0x36`), I2C port table (`DCB+0x04`), and I2C devices (`DCB+0x12`).
    let dcb = u32::from(prom_u16(&mut rd32, 0x36));
    if dcb == 0 || dcb.checked_add(0x14)? > PROM_BYTES {
        return None;
    }
    if prom_u32(&mut rd32, dcb + 6) != DCB_SIGNATURE {
        return None;
    }
    let i2c_ports = u32::from(prom_u16(&mut rd32, dcb + 4));
    let i2c_devs = u32::from(prom_u16(&mut rd32, dcb + 0x12));
    if i2c_ports == 0
        || i2c_devs == 0
        || i2c_ports.checked_add(4)? > PROM_BYTES
        || i2c_devs.checked_add(4)? > PROM_BYTES
    {
        return None;
    }
    let ports_ver = prom_u8(&mut rd32, i2c_ports);
    let ports_hsz = u32::from(prom_u8(&mut rd32, i2c_ports + 1));
    let ports_cnt = u32::from(prom_u8(&mut rd32, i2c_ports + 2));
    let ports_esz = u32::from(prom_u8(&mut rd32, i2c_ports + 3));
    let devs_hsz = u32::from(prom_u8(&mut rd32, i2c_devs + 1));
    let devs_cnt = u32::from(prom_u8(&mut rd32, i2c_devs + 2));
    let devs_esz = u32::from(prom_u8(&mut rd32, i2c_devs + 3));
    if ports_hsz < 6
        || ports_esz < 4
        || ports_cnt == 0
        || ports_cnt > 32
        || i2c_ports.checked_add(ports_hsz)? > PROM_BYTES
        || devs_hsz < 4
        || devs_esz < 4
        || devs_cnt == 0
        || devs_cnt > 32
    {
        return None;
    }
    // DCB 4.x I2C port table header +4/+5 carry the primary and secondary logical I2C ports
    // selected by bit 20 of each DCB I2C Devices entry (`_nv060134rm` `0x25a8f2..0x25a915`).
    let primary_i2c_port = u32::from(prom_u8(&mut rd32, i2c_ports + 4) & 0x0f);
    let secondary_i2c_port = u32::from(prom_u8(&mut rd32, i2c_ports + 5) & 0x0f);

    // 2. Locate Power Sensors / Devices Table v2.0 at `BIT 'P'` slot `0x28`.
    let mut i = 0u32;
    while i < tok_cnt {
        let p = bit_off + hdr_sz + i * tok_sz;
        i += 1;
        if prom_u8(&mut rd32, p) != TOKEN_PERF || prom_u8(&mut rd32, p + 1) != 2 {
            continue;
        }
        let size = u32::from(prom_u16(&mut rd32, p + 2));
        let Some(dptr) = adjust_prom_ptr(
            prom_bit_token_pointer(&mut rd32, p, tok_sz),
            image0_end,
            expansion_delta,
        ) else {
            continue;
        };
        if size > PROM_BYTES - dptr || size < PWR_SENSORS_SLOT + 4 {
            continue;
        }
        let raw_ptr = prom_u32(&mut rd32, dptr + PWR_SENSORS_SLOT);
        let ptr = adjust_prom_ptr(raw_ptr, image0_end, expansion_delta)?;
        if ptr.checked_add(4)? > PROM_BYTES {
            return None;
        }
        let ver = prom_u8(&mut rd32, ptr);
        let hsz = u32::from(prom_u8(&mut rd32, ptr + 1));
        let esz = u32::from(prom_u8(&mut rd32, ptr + 2));
        let ecnt = u32::from(prom_u8(&mut rd32, ptr + 3));
        if ver < 0x20 || hsz < 4 || esz < 13 || ecnt == 0 || ecnt > 32 {
            return None;
        }

        let mut idx = 0u32;
        while idx < ecnt {
            let eo = ptr.checked_add(hsz)?.checked_add(idx.checked_mul(esz)?)?;
            idx += 1;
            if eo.checked_add(13)? > PROM_BYTES {
                break;
            }
            if (prom_u8(&mut rd32, eo) & 0x0f) != PWR_DEV_CLASS_I2C {
                continue;
            }
            let dev_idx = u32::from(prom_u8(&mut rd32, eo + 1));
            if dev_idx >= devs_cnt {
                continue;
            }
            let dev_off = i2c_devs
                .checked_add(devs_hsz)?
                .checked_add(dev_idx.checked_mul(devs_esz)?)?;
            if dev_off.checked_add(4)? > PROM_BYTES {
                continue;
            }
            if prom_u8(&mut rd32, dev_off) != I2C_DEV_TYPE_INA3221 {
                continue;
            }
            let addr_8bit = prom_u8(&mut rd32, dev_off + 1);
            let addr_7bit = addr_8bit >> 1;
            if (addr_8bit & 1) != 0 || !(0x40..=0x43).contains(&addr_7bit) {
                continue;
            }
            let logical_port = if (prom_u8(&mut rd32, dev_off + 2) & 0x10) != 0 {
                secondary_i2c_port
            } else {
                primary_i2c_port
            };
            if logical_port == 0x0f || logical_port >= ports_cnt {
                continue;
            }
            let port_off = i2c_ports
                .checked_add(ports_hsz)?
                .checked_add(logical_port.checked_mul(ports_esz)?)?;
            if port_off.checked_add(4)? > PROM_BYTES {
                continue;
            }
            let raw_port = prom_u32(&mut rd32, port_off);
            let Some(port) =
                crate::gpu::rom_dcb::DcbI2cEntry::decode_for_version(ports_ver, raw_port)
                    .pmgr_i2c_port()
            else {
                continue;
            };
            // `_nv013039rm` `0x296f7d` / `_nv053413rm` `0x97ba1e..0x97bab2`: bit 8 of `d0`
            // (`entry[2] & 0x01`) selects UFXP8.8 mOhm (`1/256 mOhm`, Pascal/Volta) vs
            // integer mOhm (`0`, Maxwell). Normalize both encodings to UFXP8.8 mOhm.
            let use_fxp8_8 = (prom_u8(&mut rd32, eo + 2) & 0x01) != 0;
            let raw_shunts = [
                prom_u16(&mut rd32, eo + 5),
                prom_u16(&mut rd32, eo + 7),
                prom_u16(&mut rd32, eo + 9),
            ];
            let mut shunts_fxp8_8 = [0u16; 3];
            let mut valid = true;
            let mut c = 0usize;
            while c < 3 {
                let raw = raw_shunts[c];
                if use_fxp8_8 {
                    if raw > 100u16 << 8 {
                        valid = false;
                    }
                    shunts_fxp8_8[c] = raw;
                } else {
                    if raw > 100 {
                        valid = false;
                    }
                    shunts_fxp8_8[c] = raw.wrapping_shl(8);
                }
                c += 1;
            }
            let has_nonzero = shunts_fxp8_8.iter().any(|&s| s > 0);
            if valid && has_nonzero {
                return Some(VbiosIna3221 {
                    port,
                    addr_7bit,
                    shunts_fxp8_8,
                });
            }
        }
        return None;
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn read_prom_bios_version_parses_bit_biosdata() {
        let mut prom = [0u8; 0x300];
        // BIT header at 0x1b0 (matching live GV100 VBIOS 88.00.80.00.01).
        prom[0x1b0..0x1b6].copy_from_slice(&[0xff, 0xb8, b'B', b'I', b'T', 0x00]);
        prom[0x1b8] = 12; // header_size
        prom[0x1b9] = 6; // token_size
        prom[0x1ba] = 1; // token_entries
                         // Token 0 at 0x1bc: 'B' (0x42), ver=2, size=0x2c, ptr=0x023e
        prom[0x1bc..0x1c2].copy_from_slice(&[0x42, 0x02, 0x2c, 0x00, 0x3e, 0x02]);
        // BIOSDATA at 0x23e: bios_version = 0x8800_8000, oem_version = 0x01
        prom[0x23e..0x242].copy_from_slice(&0x8800_8000u32.to_le_bytes());
        prom[0x242] = 0x01;

        let got = read_prom_bios_version(|addr| {
            let off = (addr - 0x30_0000) as usize;
            if off + 4 <= prom.len() {
                u32::from_le_bytes([prom[off], prom[off + 1], prom[off + 2], prom[off + 3]])
            } else {
                0
            }
        });
        assert_eq!(got, Some((0x8800_8000, 0x01)));

        let mut params = [0u8; 16];
        params[0..4].copy_from_slice(&2u32.to_le_bytes());
        params[8..16].copy_from_slice(&0x1000u64.to_le_bytes());
        let mut nested = [0u8; 16];
        nested[0..4].copy_from_slice(&0u32.to_le_bytes());
        nested[8..12].copy_from_slice(&1u32.to_le_bytes());
        assert_eq!(
            bios_info_v1_with_version(0x8800_8000, 0x01, &params, &mut nested),
            status::OK
        );
        assert_eq!(
            u32::from_le_bytes([nested[4], nested[5], nested[6], nested[7]]),
            0x8800_8000
        );
        assert_eq!(
            u32::from_le_bytes([nested[12], nested[13], nested[14], nested[15]]),
            0x01
        );
    }

    /// PROM with a BIT header at 0x1b0 holding one token `(id, version, size, ptr)` whose
    /// data starts at 0x400 with byte 0x43 = `flags`.
    fn prom_with_token(id: u8, version: u8, size: u16, flags: u8) -> [u8; 0x600] {
        let mut prom = [0u8; 0x600];
        prom[0x1b0..0x1b6].copy_from_slice(&[0xff, 0xb8, b'B', b'I', b'T', 0x00]);
        prom[0x1b8] = 12;
        prom[0x1b9] = 6;
        prom[0x1ba] = 1;
        let s = size.to_le_bytes();
        prom[0x1bc..0x1c2].copy_from_slice(&[id, version, s[0], s[1], 0x00, 0x04]);
        prom[0x400 + 0x43] = flags;
        prom
    }

    /// PROM with a checksummed BIT header, one `'P'` token (`version`, `size`) at 0x400 whose
    /// dword 17 is `table`, and `bytes` written at `table` when it falls inside the array.
    fn prom_with_perf_test_spec(version: u8, size: u16, table: u32, bytes: &[u8]) -> [u8; 0x600] {
        let mut prom = [0u8; 0x600];
        bit_header_at(&mut prom, 0x1b0, 12, 6, 1, true);
        let s = size.to_le_bytes();
        prom[0x1bc..0x1c2].copy_from_slice(&[b'P', version, s[0], s[1], 0x00, 0x04]);
        prom[0x444..0x448].copy_from_slice(&table.to_le_bytes());
        let at = table as usize;
        if at != 0 && at + bytes.len() <= prom.len() {
            prom[at..at + bytes.len()].copy_from_slice(bytes);
        }
        prom
    }

    /// The reply bytes for a PERF TEST SPEC table, or `None`.
    fn perf_test_spec_of(prom: &[u8]) -> Option<[u8; 20]> {
        read_prom_perf_test_spec(prom_reader(prom)).map(|spec| spec.reply)
    }

    fn hex20(text: &str) -> [u8; 20] {
        let mut out = [0u8; 20];
        for (index, byte) in text.split_whitespace().enumerate() {
            out[index] = u8::from_str_radix(byte, 16).unwrap();
        }
        out
    }

    /// Stock replies with the 2-byte padding shown as `00`: the Quadro K1200 and Tesla M10
    /// replies captured under stock by SAFry76 (#1382), and the GTX 750 Ti reply of stock's
    /// own instructions under Unicorn. The tables are rebuilt from those replies.
    #[test]
    fn perf_test_spec_matches_the_qualified_stock_replies() {
        let cases: [(&[u8], &str); 3] = [
            (
                &[
                    0x10, 0x0e, 0x4c, 0x00, 0x00, 0x3f, 0x42, 0x0f, 0x00, 0x01, 0x82, 0x00, 0x1e,
                    0x51,
                ],
                "00 4c 00 00 00 00 00 00 3f 42 0f 00 01 82 00 1e 00 51 00 00",
            ),
            (
                &[0x10, 0x0e, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                "00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00",
            ),
            (
                &[
                    0x10, 0x0e, 0x45, 0x00, 0x00, 0x3f, 0x42, 0x0f, 0x00, 0x02, 0x82, 0x00, 0x1e,
                    0x47,
                ],
                "00 45 00 00 00 00 00 00 3f 42 0f 00 02 82 00 1e 00 47 00 00",
            ),
        ];
        for (table, reply) in cases {
            let prom = prom_with_perf_test_spec(2, 0x68, 0x500, table);
            assert_eq!(perf_test_spec_of(&prom), Some(hex20(reply)));
        }
    }

    /// Stock (`_nv000248rm`) ignores the version byte, takes size 13 as the short form (no byte
    /// 13) and any size from 14 up as the long form.
    #[test]
    fn perf_test_spec_header_size_selects_the_form_and_the_version_is_ignored() {
        let long = [
            0x10, 0x0e, 0x45, 0x00, 0x00, 0x3f, 0x42, 0x0f, 0x00, 0x02, 0x82, 0x00, 0x1e, 0x47,
        ];
        let expected = hex20("00 45 00 00 00 00 00 00 3f 42 0f 00 02 82 00 1e 00 47 00 00");
        let mut short = long;
        short[1] = 0x0d;
        let mut short_reply = expected;
        short_reply[17] = 0;
        let prom = prom_with_perf_test_spec(2, 0x68, 0x500, &short);
        assert_eq!(perf_test_spec_of(&prom), Some(short_reply));
        let mut version = long;
        version[0] = 0x20;
        let prom = prom_with_perf_test_spec(2, 0x68, 0x500, &version);
        assert_eq!(perf_test_spec_of(&prom), Some(expected));
        let mut wide = long;
        wide[1] = 0x40;
        let prom = prom_with_perf_test_spec(2, 0x68, 0x500, &wide);
        assert_eq!(perf_test_spec_of(&prom), Some(expected));
    }

    /// No record, so the reply keeps zero fields: a header size below 13 (stock returns 0xffff
    /// and writes nothing), a table past the PROM window (stock's unpack fails), pointer 0
    /// (stock reads the image header at offset 0; not reproduced), a `'P'` token too short for
    /// dword 17, and a version 1 token.
    #[test]
    fn perf_test_spec_is_absent_for_unusable_tables() {
        let mut small = [0u8; 14];
        small[0] = 0x10;
        small[1] = 0x0c;
        assert_eq!(
            perf_test_spec_of(&prom_with_perf_test_spec(2, 0x68, 0x500, &small)),
            None
        );
        assert_eq!(
            perf_test_spec_of(&prom_with_perf_test_spec(2, 0x68, 0, &[])),
            None
        );
        assert_eq!(
            perf_test_spec_of(&prom_with_perf_test_spec(2, 0x68, PROM_BYTES - 10, &[])),
            None
        );
        let table = [0x10, 0x0e, 0x45, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0x47];
        assert_eq!(
            perf_test_spec_of(&prom_with_perf_test_spec(2, 0x44, 0x500, &table)),
            None
        );
        assert_eq!(
            perf_test_spec_of(&prom_with_perf_test_spec(1, 0x68, 0x500, &table)),
            None
        );
        assert_eq!(read_prom_perf_test_spec(|_| 0), None);
    }

    fn prom_reader(prom: &[u8]) -> impl FnMut(u64) -> u32 + '_ {
        move |addr| {
            let off = (addr - 0x30_0000) as usize;
            if off + 4 <= prom.len() {
                u32::from_le_bytes([prom[off], prom[off + 1], prom[off + 2], prom[off + 3]])
            } else {
                0
            }
        }
    }

    /// Writes a BIT header at `off`. With `fix_checksum`, the last byte of `hdr_sz`
    /// makes the header sum to zero modulo 256.
    fn bit_header_at(
        prom: &mut [u8],
        off: usize,
        hdr_sz: u8,
        tok_sz: u8,
        tok_cnt: u8,
        fix_checksum: bool,
    ) {
        prom[off..off + 12].fill(0);
        prom[off..off + 6].copy_from_slice(&[0xff, 0xb8, b'B', b'I', b'T', 0x00]);
        prom[off + 8] = hdr_sz;
        prom[off + 9] = tok_sz;
        prom[off + 10] = tok_cnt;
        if fix_checksum && hdr_sz >= 12 {
            let mut sum = 0u8;
            let mut k = 0usize;
            while k < usize::from(hdr_sz) {
                sum = sum.wrapping_add(prom[off + k]);
                k += 1;
            }
            let last = off + usize::from(hdr_sz) - 1;
            prom[last] = prom[last].wrapping_sub(sum);
        }
    }

    /// The unchecked scanner treats the first signature as authoritative and stops on
    /// unusable sizes; the checked scanner skips it and finds the next usable header.
    #[test]
    fn prom_bit_header_stops_where_the_checked_scan_continues() {
        let mut prom = [0u8; 0x1000];
        bit_header_at(&mut prom, 0x100, 0, 6, 1, false);
        bit_header_at(&mut prom, 0x200, 12, 6, 1, true);
        let mut rd = prom_reader(&prom);
        assert_eq!(prom_bit_header(&mut rd), None);
        let mut rd = prom_reader(&prom);
        assert_eq!(prom_bit_header_checked(&mut rd), Some((0x200, 12, 6, 1)));

        let mut prom = [0u8; 0x1000];
        bit_header_at(&mut prom, 0x100, 12, 5, 1, false);
        bit_header_at(&mut prom, 0x300, 12, 8, 2, true);
        let mut rd = prom_reader(&prom);
        assert_eq!(prom_bit_header(&mut rd), None);
        let mut rd = prom_reader(&prom);
        assert_eq!(prom_bit_header_checked(&mut rd), Some((0x300, 12, 8, 2)));
    }

    /// A sizes-valid header with a bad checksum is returned by the unchecked scanner
    /// but skipped by the checked one.
    #[test]
    fn prom_bit_header_checked_skips_a_bad_checksum_only() {
        let mut prom = [0u8; 0x1000];
        bit_header_at(&mut prom, 0x100, 12, 6, 1, false);
        bit_header_at(&mut prom, 0x240, 12, 6, 2, true);
        let mut rd = prom_reader(&prom);
        assert_eq!(prom_bit_header(&mut rd), Some((0x100, 12, 6, 1)));
        let mut rd = prom_reader(&prom);
        assert_eq!(prom_bit_header_checked(&mut rd), Some((0x240, 12, 6, 2)));

        let mut prom = [0u8; 0x1000];
        bit_header_at(&mut prom, 0x100, 12, 6, 1, false);
        let mut rd = prom_reader(&prom);
        assert_eq!(prom_bit_header_checked(&mut rd), None);
    }

    /// Both scanners accept a checksummed header at a live-VBIOS-like offset.
    #[test]
    fn prom_bit_header_accepts_a_checksummed_header() {
        let mut prom = [0u8; 0x1000];
        bit_header_at(&mut prom, 0x1b0, 16, 8, 64, true);
        let mut rd = prom_reader(&prom);
        assert_eq!(prom_bit_header(&mut rd), Some((0x1b0, 16, 8, 64)));
        let mut rd = prom_reader(&prom);
        assert_eq!(prom_bit_header_checked(&mut rd), Some((0x1b0, 16, 8, 64)));
    }

    /// `_nv037435rm`: `'i'` v2 with more than 0x43 data bytes sets the gate from byte 0x43;
    /// anything else leaves it unset.
    #[test]
    fn read_prom_vbios_ecc_capable_follows_bit_info_v2_byte_0x43() {
        let p = prom_with_token(b'i', 2, 0x44, 0xfe);
        assert_eq!(read_prom_vbios_ecc_capable(prom_reader(&p)), Some(false));
        let p = prom_with_token(b'i', 2, 0x8b, 0x01);
        assert_eq!(read_prom_vbios_ecc_capable(prom_reader(&p)), Some(true));
        let p = prom_with_token(b'i', 2, 0x43, 0x00);
        assert_eq!(read_prom_vbios_ecc_capable(prom_reader(&p)), None);
        let p = prom_with_token(b'i', 1, 0x8b, 0x00);
        assert_eq!(read_prom_vbios_ecc_capable(prom_reader(&p)), None);
        let p = prom_with_token(b'B', 2, 0x8b, 0x00);
        assert_eq!(read_prom_vbios_ecc_capable(prom_reader(&p)), None);
        assert_eq!(read_prom_vbios_ecc_capable(|_| 0), None);
    }

    /// PROM with a BIT header at 0x1b0 and `tok_sz`-byte token entries
    /// `(id, version, size, data pointer)`; byte 0x43 of the data at 0x400 is `0x01` and of
    /// the data at 0x500 is `0xfe`.
    fn prom_with_tokens(tok_sz: u8, tokens: &[(u8, u8, u16, u32)]) -> [u8; 0x600] {
        let mut prom = [0u8; 0x600];
        prom[0x1b0..0x1b6].copy_from_slice(&[0xff, 0xb8, b'B', b'I', b'T', 0x00]);
        prom[0x1b8] = 12;
        prom[0x1b9] = tok_sz;
        prom[0x1ba] = tokens.len() as u8;
        let mut p = 0x1bc;
        for &(id, version, size, ptr) in tokens {
            let s = size.to_le_bytes();
            prom[p..p + 4].copy_from_slice(&[id, version, s[0], s[1]]);
            let ptr = ptr.to_le_bytes();
            let n = if tok_sz >= 8 { 4 } else { 2 };
            prom[p + 4..p + 4 + n].copy_from_slice(&ptr[..n]);
            p += usize::from(tok_sz);
        }
        prom[0x400 + 0x43] = 0x01;
        prom[0x500 + 0x43] = 0xfe;
        prom
    }

    /// 8-byte entries carry 32-bit pointers; an `'i'` token after other tokens is found;
    /// data that does not fit the 1 MiB PROM window is skipped.
    #[test]
    fn read_prom_vbios_ecc_capable_entry_layouts_and_bounds() {
        let p = prom_with_tokens(8, &[(b'i', 2, 0x44, 0x500)]);
        assert_eq!(read_prom_vbios_ecc_capable(prom_reader(&p)), Some(false));
        let p = prom_with_tokens(8, &[(b'i', 2, 0x44, 0x400)]);
        assert_eq!(read_prom_vbios_ecc_capable(prom_reader(&p)), Some(true));
        let p = prom_with_tokens(
            6,
            &[
                (b'B', 2, 0x2c, 0x23e),
                (b'2', 1, 4, 0x300),
                (b'i', 2, 0x8b, 0x500),
            ],
        );
        assert_eq!(read_prom_vbios_ecc_capable(prom_reader(&p)), Some(false));
        let p = prom_with_tokens(8, &[(b'i', 2, 0x44, 0x10_0000 - 0x43)]);
        assert_eq!(read_prom_vbios_ecc_capable(prom_reader(&p)), None);
        let p = prom_with_tokens(8, &[(b'i', 2, 0x44, 0x10_0000 - 0x44)]);
        assert_eq!(
            read_prom_vbios_ecc_capable(|a| {
                if a == 0x30_0000 + 0x10_0000 - 4 {
                    0x0100_0000
                } else {
                    prom_reader(&p)(a)
                }
            }),
            Some(true)
        );
        let p = prom_with_tokens(8, &[(b'i', 2, 0x44, 0x10_0000)]);
        assert_eq!(read_prom_vbios_ecc_capable(prom_reader(&p)), None);
    }

    /// `_nv037435rm` visits every token: +0x2c2 stays set once a v2 `'i'` token above 0x43
    /// bytes set it, +0x53c follows the last `'i'` token handled, version > 2 is skipped.
    #[test]
    fn read_prom_vbios_ecc_capable_follows_every_info_token() {
        let p = prom_with_tokens(6, &[(b'i', 2, 0x44, 0x400), (b'i', 2, 0x40, 0x400)]);
        assert_eq!(read_prom_vbios_ecc_capable(prom_reader(&p)), Some(false));
        let p = prom_with_tokens(6, &[(b'i', 2, 0x44, 0x400), (b'i', 1, 0x44, 0x400)]);
        assert_eq!(read_prom_vbios_ecc_capable(prom_reader(&p)), Some(false));
        let p = prom_with_tokens(6, &[(b'i', 2, 0x44, 0x500), (b'i', 2, 0x44, 0x400)]);
        assert_eq!(read_prom_vbios_ecc_capable(prom_reader(&p)), Some(true));
        let p = prom_with_tokens(6, &[(b'i', 2, 0x44, 0x400), (b'i', 3, 0x44, 0x500)]);
        assert_eq!(read_prom_vbios_ecc_capable(prom_reader(&p)), Some(true));
        let p = prom_with_tokens(6, &[(b'i', 2, 0x40, 0x400), (b'i', 3, 0x44, 0x500)]);
        assert_eq!(read_prom_vbios_ecc_capable(prom_reader(&p)), None);
    }

    #[test]
    fn gpu_oem_board_info_from_inforom_populates_live_obd_and_rejects_absent() {
        let mut params = [0xa5u8; 136];
        // Short buffer returns INVALID_PARAM_STRUCT.
        assert_eq!(
            gpu_oem_board_info_from_inforom(None, &mut params[..135]),
            status::INVALID_PARAM_STRUCT
        );
        // No InfoROM / no OBD returns NOT_SUPPORTED and zeroes params.
        assert_eq!(
            gpu_oem_board_info_from_inforom(None, &mut params),
            status::NOT_SUPPORTED
        );
        assert!(params.iter().all(|&b| b == 0));

        let mut ir = crate::gpu::inforom_spi::LiveInfoRom::empty();
        ir.valid = true;
        assert_eq!(
            gpu_oem_board_info_from_inforom(Some(&ir), &mut params),
            status::NOT_SUPPORTED
        );

        let mut obd = crate::gpu::vbios_devinit::InfoRomObd {
            header: crate::gpu::vbios_devinit::InfoRomObjectHeader {
                object_type: *b"OBD",
                version: 1,
                subversion: 1,
                size: 128,
                checksum: 0,
            },
            build_date: 0x2018_0615,
            marketing_name: [0; 24],
            serial_number: [0; 16],
            part_number: [0; 20],
        };
        obd.marketing_name[..10].copy_from_slice(b"Tesla V100");
        obd.serial_number[..13].copy_from_slice(b"0322718017841");
        obd.part_number[..15].copy_from_slice(b"699-2G503-0201-");
        ir.obd = Some(obd);

        assert_eq!(
            gpu_oem_board_info_from_inforom(Some(&ir), &mut params),
            status::OK
        );
        assert_eq!(
            u32::from_le_bytes([params[0], params[1], params[2], params[3]]),
            0x2018_0615
        );
        assert_eq!(&params[0x04..0x0e], b"Tesla V100");
        assert_eq!(&params[0x1c..0x29], b"0322718017841");
        assert_eq!(&params[0x44..0x53], b"699-2G503-0201-");
    }

    #[test]
    fn telemetry_parsers_extract_live_gsp_rm_fields() {
        // 0x2080_0513 thermal execute v2
        let mut therm = [0u8; 1432];
        put(&mut therm, 0, 1);
        put(&mut therm, 8, 0x2c);
        put(&mut therm, 20, 1);
        put(&mut therm, 24 + 8, 0x1500);
        put(&mut therm, 24 + 12, 0);
        assert_eq!(thermal_system_execute_v2(50, &mut therm), status::OK);
        assert_eq!(parse_thermal_system_execute_v2_temp_c(&therm), Some(50));

        // 0x101 (GET_INFO_TARGET_TYPE) and 0x301 (GET_INFO_PROVIDER_TYPE) must not be treated as temps.
        for (op, arg, val) in [(0x101u32, 1u32, 2u32), (0x301u32, 1u32, 4u32)] {
            let mut q = [0u8; 1432];
            put(&mut q, 0, 1);
            put(&mut q, 8, 0x2c);
            put(&mut q, 20, 1);
            put(&mut q, 24, 0);
            put(&mut q, 24 + 4, 1);
            put(&mut q, 24 + 8, op);
            put(&mut q, 24 + 12, arg);
            put(&mut q, 24 + 16, val);
            assert_eq!(parse_thermal_system_execute_v2_temp_c(&q), None);
        }

        // 0x2080_8546 thermal slowdown (0x0d = 97 C) and shutdown (0x16 = 100 C)
        let mut ev = [0u8; 24];
        ev[0] = 0x0d;
        put(&mut ev, 4, 97u32 << 8);
        assert_eq!(parse_thermal_event_temp_c(&ev), Some((0x0d, 97)));
        ev[0] = 0x16;
        put(&mut ev, 4, 100u32 << 8);
        assert_eq!(parse_thermal_event_temp_c(&ev), Some((0x16, 100)));

        // 0x2080_a613 power monitor (10.05 W = 10050 mW)
        let mut pwr = [0u8; 64];
        put(&mut pwr, 0x008, 10_050);
        assert_eq!(parse_pmgr_pwr_monitor_mw(&pwr), Some(10_050));

        // 0x2080_a61f power policy limit (35.00 W = 35000 mW)
        let mut lim = [0u8; 8];
        put(&mut lim, 4, 35_000);
        assert_eq!(parse_pmgr_pwr_limit_mw(&lim), Some(35_000));

        // 0x2080_9004 clock info v2 (GPC 1057 MHz, MCLK 5500 MHz)
        let mut clk = [0u8; 8 + 2 * 48];
        put(&mut clk, 4, 2);
        put(&mut clk, 8 + 4, 0x0000_0001);
        put(&mut clk, 8 + 8, 1_057_000);
        put(&mut clk, 8 + 48 + 4, 0x0000_0010);
        put(&mut clk, 8 + 48 + 8, 5_500_000);
        assert_eq!(
            parse_clk_info_v2_khz(&clk),
            (Some(1_057_000), Some(5_500_000))
        );

        // 0x2080_a097 utilization v2 (GPU 42%, MEM 17%)
        let mut util = [0u8; 1168];
        put(&mut util, 0, 2);
        put(&mut util, 4, 0x1);
        put(&mut util, 8, 42);
        put(&mut util, 20, 0x10);
        put(&mut util, 24, 17);
        put(&mut util, 0x48c, 1);
        assert_eq!(parse_perf_util_v2_pct(&util), (Some(42), Some(17)));

        // GSP-RM 580.178.04 (e.g. AD106M) and GP100 stock populate samplingPeriodUs (+0x488) with bValid=0.
        put(&mut util, 0x48c, 0);
        put(&mut util, 0x488, 200_000);
        assert_eq!(parse_perf_util_v2_pct(&util), (Some(42), Some(17)));

        // Invalid / short buffers return None.
        assert_eq!(parse_thermal_system_execute_v2_temp_c(&[0u8; 16]), None);
        assert_eq!(parse_thermal_event_temp_c(&[0u8; 8]), None);
        assert_eq!(parse_pmgr_pwr_monitor_mw(&[0u8; 8]), None);
        assert_eq!(parse_pmgr_pwr_limit_mw(&[0u8; 4]), None);
        assert_eq!(parse_clk_info_v2_khz(&[0u8; 4]), (None, None));
        assert_eq!(parse_perf_util_v2_pct(&[0u8; 32]), (None, None));
    }

    #[test]
    fn gv11b_power_limits_enforce_xavier_envelope() {
        let gv11b = pwr_limits_for_arch([0x150, 0xb, 0xa2]);
        assert_eq!(gv11b, GV11B_PWR_LIMITS);
        assert_eq!(pwr_limits_for_arch([0x140, 0, 0xa1]), GV100_PWR_LIMITS);

        let mut info = [0u8; 8620];
        assert_eq!(
            pmgr_pwr_policy_info_for_limits(gv11b, &mut info),
            status::OK
        );
        assert_eq!(get(&info, 0x03f0), 10_000);
        assert_eq!(get(&info, 0x03f4), 15_000);
        assert_eq!(get(&info, 0x03f8), 30_000);

        let mut slot = gv11b.default_mw;
        let mut req = [0u8; 12];
        put(&mut req, 4, 25_000);
        assert_eq!(
            pmgr_pwr_policy_limit_arb_input_set_for_limits(gv11b, &mut slot, &mut req),
            status::OK
        );
        assert_eq!(slot, 25_000);

        put(&mut req, 4, 5_000);
        assert_eq!(
            pmgr_pwr_policy_limit_arb_input_set_for_limits(gv11b, &mut slot, &mut req),
            status::INVALID_ARGUMENT
        );
        put(&mut req, 4, 40_000);
        assert_eq!(
            pmgr_pwr_policy_limit_arb_input_set_for_limits(gv11b, &mut slot, &mut req),
            status::INVALID_ARGUMENT
        );
        assert_eq!(slot, 25_000);

        put(&mut req, 4, 0xffff_ffff);
        assert_eq!(
            pmgr_pwr_policy_limit_arb_input_set_for_limits(gv11b, &mut slot, &mut req),
            status::OK
        );
        assert_eq!(slot, 15_000);
    }

    #[test]
    fn gv11b_power_limits_follow_dvfs_envelope() {
        use crate::gpu::gv11b_dvfs::{
            build_gv11b_hwmon_sample, max_gpcclk_for_power_mw, GV11B_GPCCLK_OPP_KHZ,
        };
        let l = GV11B_PWR_LIMITS;
        assert!(l.min_mw <= l.default_mw && l.default_mw <= l.max_mw);
        // The hwmon power cap and the RM policy envelope must agree at both ends.
        for mw in [l.min_mw, l.default_mw, l.max_mw] {
            let cap_uw = build_gv11b_hwmon_sample(None, None, None, mw).power_cap_uw;
            assert_eq!(cap_uw, u64::from(mw) * 1000);
            assert!(GV11B_GPCCLK_OPP_KHZ.contains(&max_gpcclk_for_power_mw(mw)));
        }
        // Only arch 0x150 / impl 0xb is GV11B; GV100 (0x140) and other impls are not.
        assert!(is_gv11b_arch([0x150, 0xb, 0]));
        assert!(!is_gv11b_arch([0x150, 0x0, 0]));
        assert!(!is_gv11b_arch([0x140, 0xb, 0]));
    }

    #[test]
    fn read_prom_vbios_p0_clocks_parses_pascal_p40_1080ti_and_volta_v100() {
        // Build a synthetic PCI ROM with a 0x1000-byte x86 image 0 + 0x0800-byte UEFI image 1
        // so BIT pointers > 0x1000 exercise the expansion-ROM delta shift (`_nv060069rm`).
        let build_rom = |clocks_hal: u8,
                         p0_gpc_nom: u16,
                         p0_gpc_max: u16,
                         p0_mclk: u16,
                         vp_base_gpc: Option<u16>,
                         vp_cuda_gpc: Option<u16>|
         -> [u8; 0x3000] {
            let mut rom = [0u8; 0x3000];
            // Image 0 at 0x0000: len = 0x1000 (8 * 512), code_type = 0x00, ind = 0x00
            rom[0] = 0x55;
            rom[1] = 0xaa;
            rom[0x18..0x1a].copy_from_slice(&0x0040u16.to_le_bytes());
            rom[0x40..0x44].copy_from_slice(b"PCIR");
            rom[0x50..0x52].copy_from_slice(&8u16.to_le_bytes());
            rom[0x54] = 0x00;
            rom[0x55] = 0x00;
            // Image 1 at 0x1000: len = 0x0800 (4 * 512), code_type = 0x03 (UEFI), ind = 0x80
            rom[0x1000] = 0x55;
            rom[0x1001] = 0xaa;
            rom[0x1018..0x101a].copy_from_slice(&0x0040u16.to_le_bytes());
            rom[0x1040..0x1044].copy_from_slice(b"PCIR");
            rom[0x1050..0x1052].copy_from_slice(&4u16.to_le_bytes());
            rom[0x1054] = 0x03;
            rom[0x1055] = 0x80;

            // BIT header at 0x100 with 2 tokens: 'C' (0x43) and 'P' (0x50)
            rom[0x100..0x106].copy_from_slice(b"\xff\xb8BIT\x00");
            rom[0x108] = 12; // hdr_sz
            rom[0x109] = 6; // tok_sz
            rom[0x10a] = 2; // tok_cnt
            let cksum = rom[0x100..0x10b]
                .iter()
                .fold(0u8, |acc, &b| acc.wrapping_add(b));
            rom[0x10b] = 0u8.wrapping_sub(cksum);
            // Token 0: 'C' v2, size 12, dptr 0x200
            rom[0x10c] = 0x43;
            rom[0x10d] = 2;
            rom[0x10e..0x110].copy_from_slice(&12u16.to_le_bytes());
            rom[0x110..0x112].copy_from_slice(&0x0200u16.to_le_bytes());
            // Token 1: 'P' v2, size 0x40, dptr 0x220
            rom[0x112] = 0x50;
            rom[0x113] = 2;
            rom[0x114..0x116].copy_from_slice(&0x0040u16.to_le_bytes());
            rom[0x116..0x118].copy_from_slice(&0x0220u16.to_le_bytes());

            // BIT 'C'[2] clocks_table_ptr = 0x0400 (inside image 0, unshifted)
            rom[0x208..0x20c].copy_from_slice(&0x0400u32.to_le_bytes());
            rom[0x400] = 0x10; // ver
            rom[0x401] = 7; // hsz
            rom[0x402] = 9; // esz
            rom[0x403] = 10; // ecnt
            rom[0x404] = clocks_hal;

            // BIT 'P'[+0x00] perf_table_ptr = 0x1200 (raw > 0x1000 -> actual 0x1200 + 0x0800 = 0x1a00)
            rom[0x220..0x224].copy_from_slice(&0x1200u32.to_le_bytes());
            let p5 = 0x1a00usize;
            rom[p5] = 0x50; // ver 5.0
            rom[p5 + 1] = 10; // hsz
            rom[p5 + 2] = 3; // bsz
            rom[p5 + 3] = 2; // bcnt (entry 0 = 0xff skipped, entry 1 = 0x0f P0)
            rom[p5 + 4] = 6; // csz
            rom[p5 + 5] = 10; // ccnt
            let stride = 3 + 6 * 10;
            rom[p5 + 10] = 0xff; // skipped entry
            let p0 = p5 + 10 + stride;
            rom[p0] = 0x0f; // P0
            let mclk_idx: usize = if clocks_hal <= 1 { 3 } else { 2 };
            // clk[0] = GPC
            let gpc_off = p0 + 3;
            rom[gpc_off..gpc_off + 2].copy_from_slice(&p0_gpc_nom.to_le_bytes());
            let gpc_d1 = (u32::from(p0_gpc_max) << 14) | u32::from(p0_gpc_nom);
            rom[gpc_off + 2..gpc_off + 6].copy_from_slice(&gpc_d1.to_le_bytes());
            // clk[mclk_idx] = MCLK
            let mclk_off = p0 + 3 + mclk_idx * 6;
            rom[mclk_off..mclk_off + 2].copy_from_slice(&p0_mclk.to_le_bytes());
            let mclk_d1 = (u32::from(p0_mclk) << 14) | u32::from(p0_mclk);
            rom[mclk_off + 2..mclk_off + 6].copy_from_slice(&mclk_d1.to_le_bytes());

            // Optional VPSTATE 2.0 at raw 0x1400 -> actual 0x1c00
            if let (Some(base), Some(cuda)) = (vp_base_gpc, vp_cuda_gpc) {
                rom[0x220 + 0x38..0x220 + 0x3c].copy_from_slice(&0x1400u32.to_le_bytes());
                let vp = 0x1c00usize;
                rom[vp] = 0x20; // ver 2.0
                rom[vp + 1] = 18; // hsz
                rom[vp + 2] = 1; // bsz
                rom[vp + 3] = 2; // entry count
                rom[vp + 4] = 4; // csz
                rom[vp + 5] = 10; // clocks per entry
                rom[vp + 6] = 0; // RATED_TDP -> vp[0]
                rom[vp + 7] = 1; // TURBO_BOOST -> vp[1]
                rom[vp + 8] = 0; // BOOST -> vp[0]
                rom[vp + 11] = 1; // CUDA_MAX -> vp[1]
                let vstride = 1 + 4 * 10;
                rom[vp + 18] = 15;
                rom[vp + 18 + 1..vp + 18 + 5].copy_from_slice(&u32::from(base).to_le_bytes());
                rom[vp + 18 + vstride] = 15;
                rom[vp + 18 + vstride + 1..vp + 18 + vstride + 5]
                    .copy_from_slice(&u32::from(cuda).to_le_bytes());
            }
            rom
        };

        let read_rom = |rom: &[u8]| {
            read_prom_vbios_p0_clocks(|addr| {
                let off = (addr - PROM_BASE) as usize;
                if off + 4 <= rom.len() {
                    u32::from_le_bytes(rom[off..off + 4].try_into().unwrap())
                } else {
                    0xffff_ffff
                }
            })
        };

        // 1. Tesla P40 (GP102, clocksHAL=1 -> GPC2CLK/2, MCLK at clk[3]): 3062/2=1531 MHz, 3615 MHz MCLK.
        let p40 = build_rom(1, 2606, 3062, 3615, None, None);
        assert_eq!(
            read_rom(&p40),
            Some(VbiosP0Clocks {
                base_gpc_khz: 1_303_000,
                boost_gpc_khz: 1_531_000,
                cuda_max_gpc_khz: 1_531_000,
                p0_mclk_khz: 3_615_000,
            })
        );

        // 2. Synthetic Pascal table (not a real board dump): base 1480 MHz, TURBO_BOOST and
        // CUDA_MAX 1607 MHz.
        let ti = build_rom(1, 2960, 3164, 5505, Some(2960), Some(3214));
        assert_eq!(
            read_rom(&ti),
            Some(VbiosP0Clocks {
                base_gpc_khz: 1_480_000,
                boost_gpc_khz: 1_607_000,
                cuda_max_gpc_khz: 1_607_000,
                p0_mclk_khz: 5_505_000,
            })
        );

        // 3. Synthetic Tesla V100: clocksHAL=3 uses GPCCLK directly, so TURBO_BOOST is 1530 MHz.
        let v100 = build_rom(3, 555, 1530, 877, Some(1290), Some(1530));
        assert_eq!(
            read_rom(&v100),
            Some(VbiosP0Clocks {
                base_gpc_khz: 1_290_000,
                boost_gpc_khz: 1_530_000,
                cuda_max_gpc_khz: 1_530_000,
                p0_mclk_khz: 877_000,
            })
        );

        // 4. Corrupt BIT header checksum is rejected.
        let mut bad_cksum = v100;
        bad_cksum[0x10b] ^= 1;
        assert_eq!(read_rom(&bad_cksum), None);

        // 5. Maxwell P-state 4.0 (0x40) is rejected even when VPSTATE 2.0 is present.
        let mut maxwell_p4 = ti;
        maxwell_p4[0x1a00] = 0x40;
        assert_eq!(read_rom(&maxwell_p4), None);

        // 6. Empty / un-POSTed PROM safely returns None.
        assert_eq!(read_prom_vbios_p0_clocks(|_| 0xffff_ffff), None);

        // In these Pascal PROM dumps the table ends at the pointer in BIT 'P'+0x44.
        // Each 41-byte entry holds a P-state byte and ten four-byte clocks, with GPC2 first.
        // Entry MCLK is a fallback. P-state 5.0 supplies MCLK in all three cases.
        let put_vpstate =
            |rom: &mut [u8; 0x3000], hdr: &[u8], n: usize, ents: &[(u8, u16, usize, u16)]| {
                rom[0x220 + 0x38..0x220 + 0x3c].copy_from_slice(&0x1400u32.to_le_bytes());
                let vp = 0x1c00usize;
                rom[vp..vp + hdr.len()].copy_from_slice(hdr);
                let first = vp + usize::from(hdr[1]);
                for k in 0..n {
                    rom[first + k * 41] = 0xff;
                }
                for (k, &(ps, gpc2, mclk_idx, mclk)) in ents.iter().enumerate() {
                    let e = first + k * 41;
                    rom[e] = ps;
                    rom[e + 1..e + 5].copy_from_slice(&u32::from(gpc2).to_le_bytes());
                    if mclk != 0 {
                        let off = e + 1 + 4 * mclk_idx;
                        rom[off..off + 4].copy_from_slice(&u32::from(mclk).to_le_bytes());
                    }
                }
            };

        // 7. Tesla P40, clocksHAL=2 with MCLK at clk[2].
        let mut p40v = build_rom(2, 1139, 3062, 3615, None, None);
        put_vpstate(
            &mut p40v,
            &[
                0x20, 0x10, 0x01, 0x0f, 0x04, 0x0a, 0x00, 0x03, 0x02, 0xff, 0xff, 0x01, 0xff, 0xff,
                0xff, 0xff,
            ],
            15,
            &[
                (0x0f, 2607, 2, 3615),
                (0x0f, 3062, 0, 0),
                (0x0f, 2607, 0, 0),
                (0x0f, 3062, 0, 0),
            ],
        );
        assert_eq!(
            read_rom(&p40v),
            Some(VbiosP0Clocks {
                base_gpc_khz: 1_303_500,
                boost_gpc_khz: 1_531_000,
                cuda_max_gpc_khz: 1_531_000,
                p0_mclk_khz: 3_615_000,
            })
        );

        // A disabled or invalid row can still contain a plausible TURBO_BOOST clock.
        let vp = 0x1c00;
        let stride = 41;
        let entries = vp + usize::from(p40v[vp + 1]);
        let invalid_row = entries + 4 * stride;
        p40v[invalid_row + 1..invalid_row + 5].copy_from_slice(&3200u32.to_le_bytes());
        p40v[vp + 7] = 4;
        for invalid_pstate in [0x00, 0x10, 0xff] {
            p40v[invalid_row] = invalid_pstate;
            assert_eq!(read_rom(&p40v).unwrap().boost_gpc_khz, 1_303_500);
        }

        // When CUDA_MAX is missing, neither graphics rating should use a malformed turbo clock.
        let turbo_gpc = entries + 3 * stride + 1;
        p40v[turbo_gpc..turbo_gpc + 4].copy_from_slice(&9000u32.to_le_bytes());
        p40v[vp + 7] = 3;
        p40v[vp + 11] = 0xff;
        let clocks = read_rom(&p40v).unwrap();
        assert_eq!(clocks.boost_gpc_khz, 1_303_500);
        assert_eq!(clocks.cuda_max_gpc_khz, 1_303_500);

        // 8. GTX 1080 Ti, using HAL 1 for this fixture. Stock reports 1_607_000 kHz.
        // The source of the extra 50 MHz in the GPC2 domain is unknown.
        let mut tiv = build_rom(1, 2961, 3164, 5505, None, None);
        put_vpstate(
            &mut tiv,
            &[
                0x20, 0x10, 0x01, 0x0f, 0x04, 0x0a, 0x00, 0x02, 0x01, 0x03, 0x08, 0xff, 0xff, 0xff,
                0xff, 0xff,
            ],
            15,
            &[
                (0x0f, 2961, 3, 5505),
                (0x0f, 2961, 0, 0),
                (0x0f, 3164, 0, 0),
                (0x07, 0, 0, 0),
            ],
        );
        assert_eq!(
            read_rom(&tiv),
            Some(VbiosP0Clocks {
                base_gpc_khz: 1_480_500,
                boost_gpc_khz: 1_582_000,
                cuda_max_gpc_khz: 1_582_000,
                p0_mclk_khz: 5_505_000,
            })
        );

        // 9. Tesla P100 has equal counts and distinct BOOST and TURBO_BOOST entries.
        let mut p100 = build_rom(1, 2379, 2657, 715, None, None);
        put_vpstate(
            &mut p100,
            &[
                0x20, 0x12, 0x01, 0x0a, 0x04, 0x0a, 0x00, 0x02, 0x01, 0x04, 0x06, 0x03, 0xff, 0xff,
                0xff, 0xff, 0xff, 0xff,
            ],
            10,
            &[
                (0x0f, 2379, 3, 715),
                (0x0f, 2379, 0, 0),
                (0x0f, 2657, 0, 0),
                (0x0f, 2657, 0, 0),
            ],
        );
        assert_eq!(
            read_rom(&p100),
            Some(VbiosP0Clocks {
                base_gpc_khz: 1_189_500,
                boost_gpc_khz: 1_328_500,
                cuda_max_gpc_khz: 1_328_500,
                p0_mclk_khz: 715_000,
            })
        );

        // Helper to populate Clock Domains 3.0 entries and a BIT 'P' +0x98 Factory OC v1.0 table.
        let put_factory_oc =
            |rom: &mut [u8; 0x3000], domains: &[(u8, i16, i16)], oc_bytes: &[u8]| {
                // Enlarge BIT 'P' token size from 0x40 to 0x9c so +0x98 is in bounds.
                rom[0x114..0x116].copy_from_slice(&0x009cu16.to_le_bytes());
                rom[0x403] = domains.len() as u8;
                for (idx, &(usage, dmin, dmax)) in domains.iter().enumerate() {
                    let off = 0x400 + 7 + idx * 9;
                    rom[off] = usage;
                    rom[off + 3..off + 5].copy_from_slice(&dmin.to_le_bytes());
                    rom[off + 5..off + 7].copy_from_slice(&dmax.to_le_bytes());
                }
                // Raw pointer 0x2000 (>= image0_end 0x1000) -> actual PROM offset 0x2800.
                rom[0x220 + 0x98..0x220 + 0x9c].copy_from_slice(&0x2000u32.to_le_bytes());
                rom[0x2800..0x2800 + oc_bytes.len()].copy_from_slice(oc_bytes);
            };

        let read_full_rom = |rom: &[u8]| {
            read_prom_vbios_clocks(|addr| {
                let off = (addr - PROM_BASE) as usize;
                if off + 4 <= rom.len() {
                    u32::from_le_bytes([rom[off], rom[off + 1], rom[off + 2], rom[off + 3]])
                } else {
                    0xffff_ffff
                }
            })
        };

        // 10. Real Zotac GTX 1070 AMP Extreme (GP104 19da:1435, VBIOS 86.04.50.00.98, clocksHAL=2):
        // Reference P0/VPSTATE has Base 3012 / Boost 3366 MHz GPC2CLK and 4004 MHz MCLK;
        // BIT 'P'+0x98 carries +254 MHz GPC2CLK delta, +100 MHz MCLK delta, and factory
        // Base 3265 MHz (1632.5 MHz SM) / Boost 3670 MHz (1835 MHz SM) VPSTATE targets.
        let mut zotac1070 = build_rom(2, 1139, 3822, 4004, None, None);
        put_vpstate(
            &mut zotac1070,
            &[
                0x20, 0x10, 0x01, 0x0f, 0x04, 0x0a, 0x00, 0x02, 0x01, 0x03, 0x08, 0xff, 0xff, 0xff,
                0xff, 0xff,
            ],
            15,
            &[
                (0x0f, 3012, 2, 4004),
                (0x0f, 3012, 0, 0),
                (0x0f, 3366, 0, 0),
            ],
        );
        let zotac_domains = [
            (1u8, -400i16, 2400i16), // dom[0]: GPC2CLK MASTER (OC slot 0)
            (2, 0, 0),               // dom[1]: XBAR2CLK SLAVE
            (1, -1000, 1000),        // dom[2]: MCLK MASTER (OC slot 1)
            (2, 0, 0),               // dom[3]: SYS2CLK SLAVE
            (2, 0, 0),               // dom[4]: HUB2CLK SLAVE
            (0, 600, 0),             // dom[5]: FIXED
            (0, 540, 0),             // dom[6]: FIXED
            (1, 0, 0),               // dom[7]: DISPCLK MASTER (not OC-capable)
            (2, 2, 0),               // dom[8]: HOSTCLK SLAVE
        ];
        let mut zotac_oc = [0u8; 26];
        zotac_oc[0..6].copy_from_slice(&[0x10, 6, 5, 2, 5, 2]);
        zotac_oc[6] = 1;
        zotac_oc[7..11].copy_from_slice(&254_000i32.to_le_bytes());
        zotac_oc[11] = 1;
        zotac_oc[12..16].copy_from_slice(&100_000i32.to_le_bytes());
        zotac_oc[16] = 1;
        zotac_oc[17..21].copy_from_slice(&3_265_000u32.to_le_bytes());
        zotac_oc[21] = 1;
        zotac_oc[22..26].copy_from_slice(&3_670_000u32.to_le_bytes());
        put_factory_oc(&mut zotac1070, &zotac_domains, &zotac_oc);
        // Baseline P0 decoder must never touch BIT 'P'+0x98 or the Factory OC table.
        let mut oc_touched_by_baseline = false;
        let baseline_zotac = read_prom_vbios_p0_clocks(|addr| {
            let off = (addr - PROM_BASE) as usize;
            if (0x220 + 0x98..0x220 + 0x9c).contains(&off) || (0x2800..0x281a).contains(&off) {
                oc_touched_by_baseline = true;
            }
            if off + 4 <= zotac1070.len() {
                u32::from_le_bytes([
                    zotac1070[off],
                    zotac1070[off + 1],
                    zotac1070[off + 2],
                    zotac1070[off + 3],
                ])
            } else {
                0xffff_ffff
            }
        });
        assert!(!oc_touched_by_baseline);
        assert_eq!(
            baseline_zotac,
            Some(VbiosP0Clocks {
                base_gpc_khz: 1_506_000,
                boost_gpc_khz: 1_683_000,
                cuda_max_gpc_khz: 1_683_000,
                p0_mclk_khz: 4_004_000,
            })
        );
        assert_eq!(
            read_full_rom(&zotac1070),
            Some(VbiosP0Clocks {
                base_gpc_khz: 1_632_500,
                boost_gpc_khz: 1_835_000,
                cuda_max_gpc_khz: 1_835_000,
                p0_mclk_khz: 4_104_000,
            })
        );

        // 11. Factory-overclocked GTX 1080 Ti (#631: raw VPSTATE TURBO_BOOST 3164 MHz GPC2,
        // BIT 'P'+0x98 sec2[1] = 3214000 kHz -> 1607000 kHz SM, MCLK untouched when disabled).
        let mut tiv_oc = tiv;
        let ti_domains = [
            (1u8, -400i16, 2400i16),
            (2, 0, 0),
            (2, 0, 0),
            (1, -1000, 1000), // HAL 1: MCLK at dom[3] (OC slot 1)
        ];
        let mut ti_oc_tbl = [0u8; 26];
        ti_oc_tbl[0..6].copy_from_slice(&[0x10, 6, 5, 2, 5, 2]);
        ti_oc_tbl[6] = 1;
        ti_oc_tbl[7..11].copy_from_slice(&50_000i32.to_le_bytes());
        ti_oc_tbl[11] = 0; // MCLK factory OC disabled
        ti_oc_tbl[16] = 0; // Base unchanged
        ti_oc_tbl[21] = 1;
        ti_oc_tbl[22..26].copy_from_slice(&3_214_000u32.to_le_bytes());
        put_factory_oc(&mut tiv_oc, &ti_domains, &ti_oc_tbl);
        assert_eq!(
            read_full_rom(&tiv_oc),
            Some(VbiosP0Clocks {
                base_gpc_khz: 1_480_500,
                boost_gpc_khz: 1_607_000,
                cuda_max_gpc_khz: 1_607_000,
                p0_mclk_khz: 5_505_000,
            })
        );

        // 12. Out-of-range MCLK delta and invalid OC table version are ignored without failing
        // base VBIOS clock parsing; an unsupported version at 0x2fff stops before touching 0x3000.
        let mut bad_delta = zotac1070;
        bad_delta[0x2800 + 12..0x2800 + 16].copy_from_slice(&2_000_000i32.to_le_bytes());
        assert_eq!(
            read_full_rom(&bad_delta),
            Some(VbiosP0Clocks {
                base_gpc_khz: 1_632_500,
                boost_gpc_khz: 1_835_000,
                cuda_max_gpc_khz: 1_835_000,
                p0_mclk_khz: 4_004_000,
            })
        );
        let mut bad_ver = zotac1070;
        bad_ver[0x2800] = 0x20;
        assert_eq!(
            read_full_rom(&bad_ver),
            Some(VbiosP0Clocks {
                base_gpc_khz: 1_506_000,
                boost_gpc_khz: 1_683_000,
                cuda_max_gpc_khz: 1_683_000,
                p0_mclk_khz: 4_004_000,
            })
        );
        // Place unsupported version 0x20 at actual PROM offset 0x2fff (raw 0x27ff + delta 0x800).
        let mut cross_page_bad_ver = zotac1070;
        cross_page_bad_ver[0x220 + 0x98..0x220 + 0x9c].copy_from_slice(&0x27ffu32.to_le_bytes());
        cross_page_bad_ver[0x2fff] = 0x20;
        let mut crossed_into_page3 = false;
        assert_eq!(
            read_prom_vbios_factory_oc(|addr| {
                let off = (addr - PROM_BASE) as usize;
                if off >= 0x3000 {
                    crossed_into_page3 = true;
                }
                if off + 4 <= cross_page_bad_ver.len() {
                    u32::from_le_bytes([
                        cross_page_bad_ver[off],
                        cross_page_bad_ver[off + 1],
                        cross_page_bad_ver[off + 2],
                        cross_page_bad_ver[off + 3],
                    ])
                } else {
                    0xffff_ffff
                }
            }),
            None
        );
        assert!(!crossed_into_page3);

        // 13. Clock Domains 3.5 (ver=0x35, hsz=9, esz=11, clocksHAL=3 -> gpc_div2=false):
        // sec2 values are already 1x GPCCLK kHz, signed negative MCLK deltas subtract cleanly,
        // and a distinct VPSTATE CUDA_MAX entry is preserved when sec2[1] overrides TURBO_BOOST.
        let mut turing_oc = build_rom(3, 1200, 1650, 7000, None, None);
        put_vpstate(
            &mut turing_oc,
            &[
                0x20, 0x10, 0x01, 0x0f, 0x04, 0x0a, 0x00, 0x01, 0x00, 0xff, 0xff, 0x02, 0xff, 0xff,
                0xff, 0xff,
            ],
            15,
            &[
                (0x0f, 1470, 2, 7000), // vp[0] RATED_TDP
                (0x0f, 1650, 0, 0),    // vp[1] TURBO_BOOST
                (0x0f, 1800, 0, 0),    // vp[2] distinct CUDA_MAX
            ],
        );
        turing_oc[0x114..0x116].copy_from_slice(&0x009cu16.to_le_bytes());
        turing_oc[0x400..0x405].copy_from_slice(&[0x35, 9, 11, 3, 3]);
        for (idx, &(usage, dmin, dmax)) in [
            (1u8, -1000i16, 1000i16), // dom[0]: GPCCLK MASTER (OC slot 0)
            (2, 0, 0),                // dom[1]: XBARCLK SLAVE
            (1, -1000, 3000),         // dom[2]: MCLK MASTER (OC slot 1)
        ]
        .iter()
        .enumerate()
        {
            let off = 0x409 + idx * 11;
            turing_oc[off] = usage;
            turing_oc[off + 3..off + 5].copy_from_slice(&dmin.to_le_bytes());
            turing_oc[off + 5..off + 7].copy_from_slice(&dmax.to_le_bytes());
        }
        turing_oc[0x220 + 0x98..0x220 + 0x9c].copy_from_slice(&0x2000u32.to_le_bytes());
        let mut turing_tbl = [0u8; 26];
        turing_tbl[0..6].copy_from_slice(&[0x10, 6, 5, 2, 5, 2]);
        turing_tbl[6] = 1;
        turing_tbl[7..11].copy_from_slice(&45_000i32.to_le_bytes());
        turing_tbl[11] = 1;
        turing_tbl[12..16].copy_from_slice(&(-50_000i32).to_le_bytes());
        turing_tbl[16] = 1;
        turing_tbl[17..21].copy_from_slice(&1_515_000u32.to_le_bytes());
        turing_tbl[21] = 1;
        turing_tbl[22..26].copy_from_slice(&1_695_000u32.to_le_bytes());
        turing_oc[0x2800..0x2800 + turing_tbl.len()].copy_from_slice(&turing_tbl);
        assert_eq!(
            read_full_rom(&turing_oc),
            Some(VbiosP0Clocks {
                base_gpc_khz: 1_515_000,
                boost_gpc_khz: 1_695_000,
                cuda_max_gpc_khz: 1_800_000,
                p0_mclk_khz: 6_950_000,
            })
        );
    }

    /// Neither Maxwell decoder nor the Factory OC decoder reads `BIT 'P'+0x98` on a P-state 4.0
    /// ROM even when `BIT 'P'` advertises `tsize >= 0x9c` crossing a page boundary.
    #[test]
    fn maxwell_pstate40_never_reads_factory_oc_pointer() {
        let mut prom = [0u8; 0x1100];
        bit_header_at(&mut prom, 0x1b0, 12, 8, 1, true);
        // BIT 'P' v2 with tsize=0x9c placed at 0x0fc0 so +0x98 falls on page 0x1000.
        prom[0x1bc..0x1c4].copy_from_slice(&[0x50, 0x02, 0x9c, 0x00, 0xc0, 0x0f, 0x00, 0x00]);
        prom[0x0fc0..0x0fc4].copy_from_slice(&0x0400u32.to_le_bytes());
        prom[0x0fc0 + 0x38..0x0fc0 + 0x3c].copy_from_slice(&0x0500u32.to_le_bytes());
        // P-state 4.0 at 0x400 with P0 MCLK = 900 MHz.
        prom[0x400..0x406].copy_from_slice(&[0x40, 6, 1, 4, 9, 1]);
        prom[0x406] = 0x0f;
        prom[0x407 + 3 * 4..0x409 + 3 * 4].copy_from_slice(&900u16.to_le_bytes());
        // VPSTATE 1.0 at 0x500 with boost = 901.5 MHz.
        prom[0x500..0x517].copy_from_slice(&VPSTATE_V10_HEADER);
        prom[0x517..0x51e].copy_from_slice(&[0x0f, 0x00, 0x00, 0x00, 0x00, 0x0b, 0x07]);

        let mut page1_touched = false;
        let mut rd = |addr: u64| {
            let off = (addr - PROM_BASE) as usize;
            if off >= 0x1000 {
                page1_touched = true;
            }
            if off + 4 <= prom.len() {
                u32::from_le_bytes([prom[off], prom[off + 1], prom[off + 2], prom[off + 3]])
            } else {
                0
            }
        };
        assert_eq!(
            read_prom_vbios_p0_clocks(&mut rd).map(|c| c.p0_mclk_khz),
            Some(900_000)
        );
        assert_eq!(
            read_prom_vbios_vpstate_v10_boost_khz(&mut rd),
            Some(901_500)
        );
        assert_eq!(read_prom_vbios_factory_oc(&mut rd), None);
        assert!(!page1_touched);
    }

    /// PROM with a checksummed BIT header and a `'P'` token whose data (at 0x300) points to a P-state Table 4.0 at
    /// 0x400 with the given (P-state, word of clock domain 3) entries: 1-byte base entries
    /// and 4-byte clock entries, as on GM107 VBIOS. Other clock domains hold a distinct value.
    fn prom_with_pstate40(version: u8, clock_count: u8, entries: &[(u8, u16)]) -> [u8; 0x600] {
        let mut prom = prom_with_tokens(8, &[(0x50, 2, 0x3c, 0x300)]);
        bit_header_at(&mut prom, 0x1b0, 12, 8, 1, true);
        prom[0x400 + 0x43] = 0;
        prom[0x500 + 0x43] = 0;
        prom[0x300..0x304].copy_from_slice(&0x0400u32.to_le_bytes());
        let stride = 1 + 4 * usize::from(clock_count);
        prom[0x400..0x406].copy_from_slice(&[version, 6, 1, 4, clock_count, entries.len() as u8]);
        for (i, (pstate, word)) in entries.iter().enumerate() {
            let e = 0x406 + i * stride;
            prom[e] = *pstate;
            for d in 0..usize::from(clock_count) {
                let w = if d == 3 { *word } else { 0x0438 };
                prom[e + 1 + d * 4..e + 3 + d * 4].copy_from_slice(&w.to_le_bytes());
            }
        }
        prom
    }

    /// The P0 memory clock comes from P-state 4.0 clock domain 3 (low 14 bits, MHz), and the
    /// graphics clocks stay "not provided". The P0 and P8 values are those read from VBIOS
    /// images of three GM107 boards whose stock `0x2080a026` MCLK answer equals the P0 value
    /// (#1251, #1279): GTX 850M (900 with bit 14 set; stock 900000 kHz), Tesla M10 (2600;
    /// stock 2600000 kHz on all four dies) and GTX 750 Ti (2700; stock 2700000 kHz).
    #[test]
    fn read_prom_vbios_p0_clocks_reads_maxwell_pstate40_p0_mclk() {
        for (p8, p0, khz) in [
            (405u16, 0x4000 | 900u16, 900_000u32),
            (405, 2600, 2_600_000),
            (405, 2700, 2_700_000),
            // MSI GeForce GTX 980 Ti (GM200, 10de:17c8 / 1462:3232, VBIOS 84.00.36.00.07):
            // P-state Table 4.0 P0 domain 3 word is 0x4db1 (low 14 bits = 3505 MHz).
            (405, 0x4000 | 3505, 3_505_000),
        ] {
            let prom = prom_with_pstate40(0x40, 9, &[(0x07, p8), (0x0f, p0)]);
            assert_eq!(
                read_prom_vbios_p0_clocks(prom_reader(&prom)),
                Some(VbiosP0Clocks {
                    base_gpc_khz: 0,
                    boost_gpc_khz: 0,
                    cuda_max_gpc_khz: 0,
                    p0_mclk_khz: khz,
                })
            );
        }
    }

    /// No P0 entry, too few clock domains, a clock of 0 or another table version give no
    /// memory clock: the result is `None`, as before this table was read.
    #[test]
    fn read_prom_vbios_p0_clocks_rejects_unusable_pstate40_tables() {
        for (version, count, rows) in [
            (0x40u8, 9u8, &[(0x07u8, 405u16), (0x0a, 800)][..]),
            (0x40, 3, &[(0x0f, 900)][..]),
            (0x40, 9, &[(0x0f, 0)][..]),
            (0x41, 9, &[(0x0f, 900)][..]),
        ] {
            let prom = prom_with_pstate40(version, count, rows);
            assert_eq!(read_prom_vbios_p0_clocks(prom_reader(&prom)), None);
        }
    }

    /// Synthetic PROM with a checksummed BIT header at 0x100 whose `'P'` v2 token points at
    /// 0x300, a virtual P-state table pointer at BIT `'P'`+0x38 of 0x500, and the given
    /// Virtual P-state Table 1.0 header bytes / clock entries there. Only these synthetic
    /// bytes are written, at the offsets in the header itself.
    fn prom_with_vpstate_v10(header: &[u8; 0x17], entries: &[[u8; 7]]) -> [u8; 0x800] {
        let mut prom = [0u8; 0x800];
        bit_header_at(&mut prom, 0x100, 12, 6, 1, true);
        prom[0x10c] = 0x50; // 'P' v2
        prom[0x10d] = 2;
        prom[0x10e..0x110].copy_from_slice(&0x0040u16.to_le_bytes());
        prom[0x110..0x112].copy_from_slice(&0x0300u16.to_le_bytes());
        prom[0x300 + 0x38..0x300 + 0x3c].copy_from_slice(&0x0500u32.to_le_bytes());
        prom[0x500..0x500 + header.len()].copy_from_slice(header);
        let first = 0x500 + usize::from(header[1]);
        for (i, e) in entries.iter().enumerate() {
            prom[first + i * 7..first + i * 7 + 7].copy_from_slice(e);
        }
        prom
    }

    /// Virtual P-state Table 1.0 (Maxwell) header listing 41 entries, `0x400` entry 0.
    const VPSTATE_V10_HEADER: [u8; 0x17] = [
        0x10, 0x17, 0x05, 0x02, 0x01, 0x29, 0x00, 0x00, 0x00, 0x00, 0xff, 0xff, 0xff, 0xff, 0xff,
        0x00, 0x00, 0x00, 0xff, 0xff, 0x00, 0xff, 0x01,
    ];

    /// Maxwell's Virtual P-state Table 1.0 supplies the 0x400 boost clock on its own; the other
    /// three fields stay 0 (not provided) for the caller's architecture defaults.
    #[test]
    fn read_prom_vbios_p0_clocks_reads_maxwell_vpstate_v10_boost() {
        let prom = prom_with_vpstate_v10(
            &VPSTATE_V10_HEADER,
            &[
                [0x0f, 0x00, 0x00, 0x00, 0x00, 0x0b, 0x07],
                [0x0f, 0x00, 0x00, 0x00, 0x00, 0x0e, 0x01],
            ],
        );
        assert_eq!(
            read_prom_vbios_clocks(prom_reader(&prom)),
            Some(VbiosP0Clocks {
                base_gpc_khz: 0,
                boost_gpc_khz: 901_500,
                cuda_max_gpc_khz: 0,
                p0_mclk_khz: 0,
            })
        );

        // A Tesla M10 header (30 entries, other slots 0xff) also names entry 0; the entry
        // bytes here are synthetic.
        let thirty: [u8; 0x17] = [
            0x10, 0x17, 0x05, 0x02, 0x01, 0x1e, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff,
            0xff, 0x00, 0x00, 0x00, 0xff, 0xff, 0x00, 0xff, 0xff,
        ];
        let prom = prom_with_vpstate_v10(
            &thirty,
            &[
                [0x0f, 0x00, 0x00, 0x00, 0x00, 0x0b, 0x07],
                [0x0f, 0x00, 0x00, 0x00, 0x00, 0x0e, 0x01],
            ],
        );
        assert_eq!(
            read_prom_vbios_clocks(prom_reader(&prom)).map(|c| c.boost_gpc_khz),
            Some(901_500)
        );

        // On the measured GTX 750 Ti (bytes 15/16/17 = 02 00 01), byte-16 row 0 resolves to
        // entry 0 (stock CLOCK_RATE 1084500), not the byte-17 BASE entry.
        let mut second = VPSTATE_V10_HEADER;
        second[15] = 2;
        second[17] = 1;
        let prom = prom_with_vpstate_v10(
            &second,
            &[
                [0x0f, 0x00, 0x00, 0x00, 0x00, 0x79, 0x08], // 2169
                [0x0f, 0x00, 0x00, 0x00, 0x00, 0xf7, 0x07], // 2039
            ],
        );
        assert_eq!(
            read_prom_vbios_clocks(prom_reader(&prom)).map(|c| c.boost_gpc_khz),
            Some(1_084_500)
        );

        // Quadro M2000M (10de:13b0, Dell 1028:06d9), VBIOS 82.07.8F.00.1B. Source:
        // ruckc's ROM slice and SHA-256 in nvdriver issue #1337, comment 7640719623.
        // The supplied 44-byte slice has an 80-row header and three populated rows; rows 3..79
        // are the reported 0xff placeholders. The full table SHA-256 is
        // c6fc55826a167d30723ace5247e4fdf671fe105bfa3047dc64998af504a9c2fd.
        let m2000m: [u8; 0x17] = [
            0x10, 0x17, 0x05, 0x02, 0x01, 0x50, 0x00, 0x00, 0x00, 0x00, 0xff, 0xff, 0xff, 0xff,
            0xff, 0x01, 0x00, 0x01, 0xff, 0xff, 0x00, 0xff, 0x02,
        ];
        let mut rows = [[0xff, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00]; 80];
        rows[0] = [0x0f, 0x00, 0x00, 0x00, 0x00, 0xe2, 0x08]; // 2274 => 1,137,000 kHz
        rows[1] = [0x0f, 0x00, 0x00, 0x00, 0x00, 0x94, 0x08]; // 2196 => 1,098,000 kHz
        rows[2] = [0x0f, 0x00, 0x00, 0x00, 0x00, 0x0e, 0x01]; // 270 => 135,000 kHz
        let prom = prom_with_vpstate_v10(&m2000m, &rows);
        assert_eq!(
            read_prom_vbios_clocks(prom_reader(&prom)).map(|c| c.boost_gpc_khz),
            Some(1_137_000)
        );
        for (row, expected_khz) in [(1, 1_098_000), (2, 135_000)] {
            let mut selected = m2000m;
            selected[16] = row;
            let prom = prom_with_vpstate_v10(&selected, &rows);
            assert_eq!(
                read_prom_vbios_clocks(prom_reader(&prom)).map(|c| c.boost_gpc_khz),
                Some(expected_khz)
            );
        }
    }

    /// An absent/out-of-range row, invalid P-state byte and clock outside the GPU range leave
    /// the table unusable.
    #[test]
    fn read_prom_vbios_p0_clocks_rejects_unusable_maxwell_vpstate_v10() {
        // Byte 16 = 0xff (no key for 0x400).
        let mut no_index = VPSTATE_V10_HEADER;
        no_index[16] = 0xff;
        let prom = prom_with_vpstate_v10(&no_index, &[[0x0f, 0x00, 0x00, 0x00, 0x00, 0x0b, 0x07]]);
        assert_eq!(read_prom_vbios_clocks(prom_reader(&prom)), None);

        // Row 1 resolves directly, while the skipped/placeholder row 0 still counts in index.
        let mut second_row = VPSTATE_V10_HEADER;
        second_row[16] = 1;
        let prom = prom_with_vpstate_v10(
            &second_row,
            &[
                [0xff, 0x00, 0x00, 0x00, 0x00, 0, 0],
                [0x0f, 0x00, 0x00, 0x00, 0x00, 0x0e, 0x01],
            ],
        );
        assert_eq!(
            read_prom_vbios_clocks(prom_reader(&prom)).map(|c| c.boost_gpc_khz),
            Some(135_000)
        );

        // A key outside the available row count is also rejected.
        let mut out_of_range = VPSTATE_V10_HEADER;
        out_of_range[5] = 1;
        out_of_range[16] = 5;
        let prom =
            prom_with_vpstate_v10(&out_of_range, &[[0x0f, 0x00, 0x00, 0x00, 0x00, 0x0b, 0x07]]);
        assert_eq!(read_prom_vbios_clocks(prom_reader(&prom)), None);

        // Rows with P-state 0 or 0x10 are not registered; 0xff is a skipped placeholder.
        for pstate in [0x00, 0x10, 0xff] {
            let prom = prom_with_vpstate_v10(
                &VPSTATE_V10_HEADER,
                &[[pstate, 0x00, 0x00, 0x00, 0x00, 0x0b, 0x07]],
            );
            assert_eq!(read_prom_vbios_clocks(prom_reader(&prom)), None);
        }

        // Clocks of 0 kHz and of 16_383 * 500 kHz are outside 100 MHz..=3.5 GHz.
        for clock in [[0x00, 0x00], [0xff, 0xff]] {
            let mut low = VPSTATE_V10_HEADER;
            low[5] = 1;
            let prom =
                prom_with_vpstate_v10(&low, &[[0x0f, 0x00, 0x00, 0x00, 0x00, clock[0], clock[1]]]);
            assert_eq!(read_prom_vbios_clocks(prom_reader(&prom)), None);
        }

        // A P-state 5.0 table keeps the 1.0 path off.
        let mut prom = prom_with_vpstate_v10(
            &VPSTATE_V10_HEADER,
            &[[0x0f, 0x00, 0x00, 0x00, 0x00, 0x0b, 0x07]],
        );
        prom[0x300] = 0x00;
        prom[0x301] = 0x06;
        prom[0x600] = 0x50;
        assert_eq!(read_prom_vbios_clocks(prom_reader(&prom)), None);
    }

    /// The memory clock decoder never touches the Virtual P-state 1.0 table, so a failed page
    /// fetch for that table cannot discard the memory clock; the combined reader reports both.
    #[test]
    fn read_prom_vbios_p0_clocks_leaves_maxwell_vpstate_v10_unread() {
        let mut prom = prom_with_pstate40(0x40, 9, &[(0x0f, 900)]);
        prom[0x300 + 0x38..0x300 + 0x3c].copy_from_slice(&0x0500u32.to_le_bytes());
        prom[0x500..0x517].copy_from_slice(&VPSTATE_V10_HEADER);
        prom[0x517..0x51e].copy_from_slice(&[0x0f, 0x00, 0x00, 0x00, 0x00, 0x0b, 0x07]);

        let mut table_read = false;
        let mut rd = prom_reader(&prom);
        let clocks = read_prom_vbios_p0_clocks(|addr| {
            table_read |= (PROM_BASE + 0x500..PROM_BASE + 0x51e).contains(&addr);
            rd(addr)
        });
        assert!(!table_read);
        assert_eq!(
            clocks.map(|c| (c.boost_gpc_khz, c.p0_mclk_khz)),
            Some((0, 900_000))
        );
        assert_eq!(
            read_prom_vbios_clocks(prom_reader(&prom)).map(|c| (c.boost_gpc_khz, c.p0_mclk_khz)),
            Some((901_500, 900_000))
        );
    }

    #[test]
    fn cached_prom_page_caches_valid_and_skips_failed_page_retries() {
        let mut buf = [0u8; 4096];
        let mut cache = CachedPromPage::new(&mut buf);
        let mut calls = 0u32;

        // Out-of-range reads do not invoke fetch_page.
        assert_eq!(
            cache.read32(PROM_BASE - 4, |_, _| {
                calls += 1;
                true
            }),
            0
        );
        assert_eq!(
            cache.read32(PROM_BASE + u64::from(PROM_BYTES), |_, _| {
                calls += 1;
                true
            }),
            0
        );
        assert_eq!(calls, 0);

        // A failing page-0 read is recorded and not retried across scanned offsets.
        let mut rd_fail = |addr: u64| {
            cache.read32(addr, |_pg, _dst| {
                calls += 1;
                false
            })
        };
        assert_eq!(read_prom_bios_version(&mut rd_fail), None);
        assert_eq!(calls, 1);

        // A subsequent valid page-1 read succeeds and caches across multiple words.
        calls = 0;
        assert_eq!(
            cache.read32(PROM_BASE + 0x1000, |pg, dst| {
                calls += 1;
                assert_eq!(pg, 0x1000);
                dst[0..4].copy_from_slice(&0x1234_5678u32.to_le_bytes());
                dst[4..8].copy_from_slice(&0x9abc_def0u32.to_le_bytes());
                true
            }),
            0x1234_5678
        );
        assert_eq!(
            cache.read32(PROM_BASE + 0x1004, |_, _| {
                calls += 1;
                true
            }),
            0x9abc_def0
        );
        assert_eq!(calls, 1);

        // Page 0 remains marked as failed until another page fails.
        assert_eq!(
            cache.read32(PROM_BASE + 0x10, |_, _| {
                calls += 1;
                true
            }),
            0
        );
        assert_eq!(calls, 1);
        assert!(cache.take_read_failure());
        assert!(!cache.take_read_failure());
    }

    #[test]
    fn cached_prom_page_invalidates_prior_page_when_next_fetch_fails() {
        let mut buf = [0u8; 4096];
        let mut cache = CachedPromPage::new(&mut buf);

        assert_eq!(
            cache.read32(PROM_BASE, |pg, dst| {
                assert_eq!(pg, 0);
                dst[0..4].copy_from_slice(&0x1122_3344u32.to_le_bytes());
                true
            }),
            0x1122_3344
        );
        assert!(!cache.take_read_failure());

        // A failing page-1 fetch that mutates `dst` must invalidate cached page 0
        // and record the read failure.
        assert_eq!(
            cache.read32(PROM_BASE + 0x1000, |pg, dst| {
                assert_eq!(pg, 0x1000);
                dst[0..4].copy_from_slice(&0xdead_beefu32.to_le_bytes());
                false
            }),
            0
        );
        assert!(cache.take_read_failure());

        let mut refetched_page0 = false;
        assert_eq!(
            cache.read32(PROM_BASE, |pg, dst| {
                assert_eq!(pg, 0);
                refetched_page0 = true;
                dst[0..4].copy_from_slice(&0x1122_3344u32.to_le_bytes());
                true
            }),
            0x1122_3344
        );
        assert!(refetched_page0);
        assert!(!cache.take_read_failure());
    }

    #[test]
    fn gsp_pmgr_legacy_policy_remap_targets_legacy_rtp_only() {
        // AD106M / mobile Ada: boot telemetry found policy 0x08, then try 0x03 fallback.
        assert_eq!(
            gsp_pmgr_legacy_policy_remap_candidates(0x2080_e61e, 12, 0x01, Some(0x08)),
            [Some(0x08), Some(0x03), None]
        );
        // Paired ARB_INPUT_GET (nvmlDeviceGetPowerManagementLimit) also hardcodes 0x01.
        assert_eq!(
            gsp_pmgr_legacy_policy_remap_candidates(0x2080_a61d, 12, 0x01, Some(0x00)),
            [Some(0x00), Some(0x08), Some(0x03)]
        );
        // Without boot discovery, still falls back to [0x08, 0x03].
        assert_eq!(
            gsp_pmgr_legacy_policy_remap_candidates(0x2080_e61e, 12, 0x01, None),
            [Some(0x08), Some(0x03), None]
        );
        // Explicit non-0x01 policies, wrong commands, or short buffers are untouched.
        assert_eq!(
            gsp_pmgr_legacy_policy_remap_candidates(0x2080_e61e, 12, 0x08, Some(0x08)),
            [None, None, None]
        );
        assert_eq!(
            gsp_pmgr_legacy_policy_remap_candidates(0x2080_a61f, 8, 0x01, Some(0x08)),
            [None, None, None]
        );
        assert_eq!(
            gsp_pmgr_legacy_policy_remap_candidates(0x2080_e61e, 8, 0x01, Some(0x08)),
            [None, None, None]
        );
    }

    #[test]
    fn read_prom_vbios_volt_pwm_v50_parses_gm200_and_decodes_live_vid0() {
        // Exact MSI GTX 980 Ti GAMING 6G (GM200, VBIOS 84.00.36.00.07) Voltage Device Table 5.0
        // header (29 bytes) at BIT 'P' slot +0x0c.
        let mut prom = [0u8; 0x500];
        let mut bit_p = [0u8; 0x10];
        bit_p[0x0c..0x10].copy_from_slice(&0x380u32.to_le_bytes());
        prom[0x280..0x290].copy_from_slice(&bit_p);
        prom[0x380..0x39d].copy_from_slice(&[
            0x50, 0x1d, 0x04, 0x08, 0x03, 0x03, 0xf0, 0x41, 0x0f, 0xff, 0x1a, 0x28, 0x09, 0x00,
            0x78, 0x74, 0x13, 0x00, 0x1a, 0x28, 0x09, 0x01, 0x56, 0x4a, 0x0a, 0x00, 0x00, 0x80,
            0x00,
        ]);
        // BIT header at 0x1b0 with 1 token ('P' v2) and valid zero-sum checksum.
        prom[0x1b0..0x1b6].copy_from_slice(&[0xff, 0xb8, b'B', b'I', b'T', 0x00]);
        prom[0x1b8] = 12;
        prom[0x1b9] = 6;
        prom[0x1ba] = 1;
        let sum = prom[0x1b0..0x1bb]
            .iter()
            .fold(0u8, |acc, &b| acc.wrapping_add(b));
        prom[0x1bb] = sum.wrapping_neg();
        prom[0x1bc..0x1c2].copy_from_slice(&[b'P', 0x02, 0x10, 0x00, 0x80, 0x02]);

        let vp = read_prom_vbios_volt_pwm_v50(prom_reader(&prom)).expect("valid v5.0 PWM table");
        assert_eq!(
            vp,
            VbiosVoltPwmV50 {
                min_uv: 600_090,
                max_uv: 1_275_000,
                base_uv: 600_090,
                offset_scale_uv: 674_390,
            }
        );

        // Live GM200 P8 idle VID0 PWM: 0x20340 = 0x84 (period 132), 0x20344 = 0x49 (duty 73)
        // -> 600_090 + (73 * 674_390) / 132 = 973_048 uV.
        let uv = vp.live_volt_uv(|off| match off {
            0x2_0340 => 0x0000_0084,
            0x2_0344 => 0x0000_0049,
            _ => 0,
        });
        assert_eq!(uv, Some(973_048));

        // Reject bad PRI reads, zero period, duty > period.
        assert_eq!(vp.live_volt_uv(|_| 0xbadf_1234), None);
        assert_eq!(vp.live_volt_uv(|_| 0), None);
        assert_eq!(
            vp.live_volt_uv(|off| if off == 0x2_0340 { 100 } else { 101 }),
            None
        );

        // Non-PWM mode (byte4 & 0x0f != 3) or wrong version returns None.
        prom[0x384] = 0x01;
        assert_eq!(read_prom_vbios_volt_pwm_v50(prom_reader(&prom)), None);
        prom[0x384] = 0x03;
        prom[0x380] = 0x40;
        assert_eq!(read_prom_vbios_volt_pwm_v50(prom_reader(&prom)), None);
    }

    #[test]
    fn volt_pwm_v50_handles_negative_offset_scale_inversion() {
        // Signed 22-bit negative offset_scale_uv (-500_000 uV) inverts duty = period - raw_duty.
        let neg_raw = (-500_000i32 as u32) & 0x003f_ffff;
        assert_eq!(sign_extend_volt_v50_22(neg_raw), -500_000);

        let vp = VbiosVoltPwmV50 {
            min_uv: 700_000,
            max_uv: 1_250_000,
            base_uv: 1_200_000,
            offset_scale_uv: -500_000,
        };
        // period = 100, raw duty = 60 -> eff_duty = 40 -> 1_200_000 + (40 * -500_000) / 100 = 1_000_000 uV.
        let uv = vp.live_volt_uv(|off| match off {
            0x2_0340 => 100,
            0x2_0344 => 60,
            _ => 0,
        });
        assert_eq!(uv, Some(1_000_000));
    }

    #[test]
    fn read_prom_vbios_volt_pwm_v50_parses_gm107_and_decodes_stock_vid_duties() {
        // EVGA GeForce GTX 750 Ti (GM107, 10de:1380, subsystem 3842:3751, VBIOS 82.07.32.00.50).
        // Voltage Device Table 5.0 header (29 bytes) at ROM 0x77eb, BIT 'P' v2 data 0x2c1,
        // slot +0x0c. ROM sha256 6c967247...d9ee1733 (166,912 bytes).
        let mut prom = [0u8; 0x500];
        let mut bit_p = [0u8; 0x10];
        bit_p[0x0c..0x10].copy_from_slice(&0x380u32.to_le_bytes());
        prom[0x280..0x290].copy_from_slice(&bit_p);
        prom[0x380..0x39d].copy_from_slice(&[
            0x50, 0x1d, 0x04, 0x08, 0x03, 0x03, 0x88, 0x2a, 0x11, 0xff, 0xc0, 0x27, 0x09, 0x00,
            0x80, 0x4f, 0x12, 0x00, 0xc0, 0x27, 0x09, 0x01, 0xc0, 0x27, 0x09, 0x00, 0x00, 0x80,
            0x00,
        ]);
        prom[0x1b0..0x1b6].copy_from_slice(&[0xff, 0xb8, b'B', b'I', b'T', 0x00]);
        prom[0x1b8] = 12;
        prom[0x1b9] = 6;
        prom[0x1ba] = 1;
        let sum = prom[0x1b0..0x1bb]
            .iter()
            .fold(0u8, |acc, &b| acc.wrapping_add(b));
        prom[0x1bb] = sum.wrapping_neg();
        prom[0x1bc..0x1c2].copy_from_slice(&[b'P', 0x02, 0x10, 0x00, 0x80, 0x02]);

        let vp = read_prom_vbios_volt_pwm_v50(prom_reader(&prom)).expect("valid v5.0 PWM table");
        assert_eq!(
            vp,
            VbiosVoltPwmV50 {
                min_uv: 600_000,
                max_uv: 1_200_000,
                base_uv: 600_000,
                offset_scale_uv: 600_000,
            }
        );

        // (0x20340, 0x20344) values that stock 580.178.04 read back on this board
        // (mmiotrace stock-clock.HCQg1REx). 600_000 / 96 = 6_250 uV per duty step, exact.
        for (period, duty, uv) in [
            (0x60, 0x36, 937_500),   // before the driver's first write (POST value)
            (0x60, 0x41, 1_006_250), // first write after load
            (0x60, 0x3a, 962_500),   // idle
            (0x60, 0x48, 1_050_000), // P0 step 42
            (0x60, 0x58, 1_150_000), // P0 step 50
            (0x60, 0x60, 1_200_000), // P0 step 52: duty == period gives max_uv
        ] {
            let got = vp.live_volt_uv(|off| match off {
                0x2_0340 => period,
                0x2_0344 => duty,
                _ => 0,
            });
            assert_eq!(got, Some(uv), "period {period:#x} duty {duty:#x}");
        }
    }

    #[test]
    fn fan_cooler_info_and_status_match_580_and_headless_contract() {
        // Headless board (None): info returns zero-filled OK, status returns NOT_SUPPORTED.
        let mut info = [0xffu8; 528];
        assert_eq!(fan_cooler_get_info(None, &mut info), status::OK);
        assert!(info.iter().all(|&b| b == 0));

        let mut st = [0u8; 776];
        put(&mut st, 4, 1);
        assert_eq!(fan_cooler_get_status(None, &mut st), status::NOT_SUPPORTED);

        // Active PWM cooler (e.g. 50% = 0x8000): info reports cooler 0, status populates
        // levelCurrent (+0x10) and levelTarget (+0x18).
        assert_eq!(fan_cooler_get_info(Some(0x8000), &mut info), status::OK);
        assert_eq!(get(&info, 0x04), 1);
        assert_eq!(get(&info, 0x08), 1);
        assert_eq!(get(&info, 0x10), FAN_COOLER_TYPE_ACTIVE_PWM);

        put(&mut st, 4, 1);
        assert_eq!(fan_cooler_get_status(Some(0x8000), &mut st), status::OK);
        assert_eq!(get(&st, 0x04), 1);
        assert_eq!(get(&st, 0x08), FAN_COOLER_TYPE_ACTIVE_PWM);
        assert_eq!(get(&st, 0x10), 0x8000);
        assert_eq!(get(&st, 0x18), 0x8000);

        // Invalid cooler mask rejected.
        put(&mut st, 4, 2);
        assert_eq!(
            fan_cooler_get_status(Some(0x8000), &mut st),
            status::INVALID_ARGUMENT
        );
    }

    #[test]
    fn read_prom_vbios_pwr_limits_parses_gm200_980ti_policy30() {
        let mut prom = prom_with_tokens(8, &[(0x50, 2, 0x30, 0x300)]);
        bit_header_at(&mut prom, 0x1b0, 12, 8, 1, true);
        prom[0x400 + 0x43] = 0;
        prom[0x500 + 0x43] = 0;
        // BIT 'P' +0x2c -> Power Policy Table 3.0 at 0x380.
        prom[0x300 + 0x2c..0x300 + 0x30].copy_from_slice(&0x0380u32.to_le_bytes());
        // Header from physical MSI GeForce GTX 980 Ti (GM200, 1462:3232, VBIOS 84.00.36.00.07):
        // ver=0x30, hdr_sz=31, ent_sz=46, ent_cnt=15, tgpPolicyIdx=5.
        prom[0x380] = 0x30;
        prom[0x381] = 31;
        prom[0x382] = 46;
        prom[0x383] = 15;
        prom[0x38a] = 5;
        let e5 = 0x380 + 31 + 5 * 46;
        prom[e5] = 0x21;
        prom[e5 + 1] = 0x03;
        prom[e5 + 2..e5 + 6].copy_from_slice(&150_000u32.to_le_bytes());
        prom[e5 + 6..e5 + 10].copy_from_slice(&275_000u32.to_le_bytes());
        prom[e5 + 10..e5 + 14].copy_from_slice(&300_000u32.to_le_bytes());

        assert_eq!(
            read_prom_vbios_pwr_limits(prom_reader(&prom)),
            Some(PwrLimits {
                min_mw: 150_000,
                default_mw: 275_000,
                max_mw: 300_000,
            })
        );

        // Out-of-range tgpPolicyIdx (0xff) yields None.
        prom[0x38a] = 0xff;
        assert_eq!(read_prom_vbios_pwr_limits(prom_reader(&prom)), None);

        // Non-3.x version yields None.
        prom[0x38a] = 5;
        prom[0x380] = 0x20;
        assert_eq!(read_prom_vbios_pwr_limits(prom_reader(&prom)), None);
    }

    #[test]
    fn read_prom_vbios_ina3221_parses_gm200_dcb_and_pwr_sensors() {
        // Exact MSI GeForce GTX 980 Ti GAMING 6G (GM200, VBIOS 84.00.36.00.07) layout:
        // DCB 4.1 -> I2C ports (4.1, port[0] = 0x1000_03e0 -> PMGR port 0),
        // DCB+0x12 I2C devices (4.0, dev[0] = 4e 80 00 00 -> INA3221 @ 7-bit 0x40, port 0),
        // BIT 'P' +0x28 Power Sensors (2.0, entry[0] = type 1, dev 0, shunts [5, 5, 5] mOhm).
        let mut prom = [0u8; 0x600];
        // DCB pointer at 0x36 -> 0x200
        prom[0x36..0x38].copy_from_slice(&0x0200u16.to_le_bytes());
        prom[0x200] = 0x41;
        prom[0x201] = 27;
        prom[0x204..0x206].copy_from_slice(&0x0240u16.to_le_bytes()); // DCB+0x04 I2C ports
        prom[0x206..0x20a].copy_from_slice(&0x4edc_bdcbu32.to_le_bytes()); // "DCBN"
        prom[0x212..0x214].copy_from_slice(&0x0280u16.to_le_bytes()); // DCB+0x12 I2C devices

        // DCB I2C port table at 0x240: ver=0x41, hsz=6, cnt=3, esz=4, primary=2, secondary=0x0f
        prom[0x240..0x246].copy_from_slice(&[0x41, 0x06, 0x03, 0x04, 0x02, 0x0f]);
        prom[0x246..0x24a].copy_from_slice(&0x1000_03e0u32.to_le_bytes());
        prom[0x24a..0x24e].copy_from_slice(&0x8000_03e1u32.to_le_bytes());
        prom[0x24e..0x252].copy_from_slice(&0x8000_03e2u32.to_le_bytes());

        // DCB I2C devices table at 0x280: ver=0x40, hsz=5, cnt=2, esz=4
        prom[0x280..0x285].copy_from_slice(&[0x40, 0x05, 0x02, 0x04, 0x01]);
        prom[0x285..0x289].copy_from_slice(&[0x4e, 0x80, 0x00, 0x00]);
        prom[0x289..0x28d].copy_from_slice(&[0xff, 0x00, 0x00, 0x00]);

        // BIT 'P' data at 0x300 (0x30 bytes), slot +0x28 -> 0x400
        prom[0x328..0x32c].copy_from_slice(&0x0400u32.to_le_bytes());
        // Power Sensors Table v2.0 at 0x400: ver=0x20, hsz=8, esz=21, ecnt=1
        prom[0x400..0x408].copy_from_slice(&[0x20, 0x08, 0x15, 0x01, 0xff, 0x8b, 0x00, 0x00]);
        prom[0x408..0x41d].copy_from_slice(&[
            0x01, 0x00, 0x00, 0x00, 0x00, 0x05, 0x00, 0x05, 0x00, 0x05, 0x00, 0x07, 0x78, 0x00,
            0x00, 0x34, 0x00, 0x00, 0x00, 0x00, 0x00,
        ]);

        // BIT header at 0x1b0 with 1 token ('P' v2) and zero-sum checksum.
        prom[0x1b0..0x1b6].copy_from_slice(&[0xff, 0xb8, b'B', b'I', b'T', 0x00]);
        prom[0x1b8] = 12;
        prom[0x1b9] = 6;
        prom[0x1ba] = 1;
        let sum = prom[0x1b0..0x1bb]
            .iter()
            .fold(0u8, |acc, &b| acc.wrapping_add(b));
        prom[0x1bb] = sum.wrapping_neg();
        prom[0x1bc..0x1c2].copy_from_slice(&[b'P', 0x02, 0x30, 0x00, 0x00, 0x03]);

        assert_eq!(
            read_prom_vbios_ina3221(prom_reader(&prom)),
            Some(VbiosIna3221 {
                port: 2,
                addr_7bit: 0x40,
                shunts_fxp8_8: [0x0500, 0x0500, 0x0500],
            })
        );

        // Pascal Tesla P40 (GP102, 10de:1b38) Power Sensors v2.0 entry: `entry[2] = 0x01`
        // (`bUseFx8_8 = true`) with UFXP8.8 shunts `[0x0500, 0x0500, 0x0500]` (5.0 mOhm).
        prom[0x408..0x41d].copy_from_slice(&[
            0x01, 0x00, 0x01, 0x00, 0x00, 0x00, 0x05, 0x00, 0x05, 0x00, 0x05, 0x07, 0x74, 0x00,
            0x30, 0xcb, 0x00, 0x00, 0x00, 0x00, 0x00,
        ]);
        assert_eq!(
            read_prom_vbios_ina3221(prom_reader(&prom)),
            Some(VbiosIna3221 {
                port: 2,
                addr_7bit: 0x40,
                shunts_fxp8_8: [0x0500, 0x0500, 0x0500],
            })
        );

        // Bit 20 (`entry[2] & 0x10`) selects secondary port (`DCB_I2C_HDR[5]`).
        prom[0x245] = 0x01;
        prom[0x287] = 0x10;
        assert_eq!(
            read_prom_vbios_ina3221(prom_reader(&prom)),
            Some(VbiosIna3221 {
                port: 1,
                addr_7bit: 0x40,
                shunts_fxp8_8: [0x0500, 0x0500, 0x0500],
            })
        );
        prom[0x245] = 0x0f;
        assert_eq!(read_prom_vbios_ina3221(prom_reader(&prom)), None);
        prom[0x287] = 0x00;

        // Non-INA3221 I2C device type (e.g. 0x45) -> None.
        prom[0x285] = 0x45;
        assert_eq!(read_prom_vbios_ina3221(prom_reader(&prom)), None);
        prom[0x285] = 0x4e;

        // Invalid 7-bit INA3221 address (outside 0x40..=0x43) -> None.
        prom[0x286] = 0x90;
        assert_eq!(read_prom_vbios_ina3221(prom_reader(&prom)), None);
        prom[0x286] = 0x80;

        // Corrupt DCB signature -> None.
        prom[0x206] = 0x00;
        assert_eq!(read_prom_vbios_ina3221(prom_reader(&prom)), None);
    }

    #[test]
    fn pmgr_pwr_monitor_status_with_mw_preserves_low_and_high_power() {
        let mut buf = [0u8; 16916];
        assert_eq!(
            pmgr_pwr_monitor_status_with_mw(0, &mut buf),
            status::NOT_SUPPORTED
        );
        for &mw in &[620u32, 19_270, 350_000] {
            buf.fill(0);
            assert_eq!(pmgr_pwr_monitor_status_with_mw(mw, &mut buf), status::OK);
            for &off in &[0x008usize, 0x010, 0x024] {
                assert_eq!(
                    u32::from_le_bytes(buf[off..off + 4].try_into().unwrap()),
                    mw
                );
            }
        }
    }
}
