//! #136 (opt-in, `v100_pmu_power=1`): the nine PMU board-object groups the stock 580.178.04 RM sends
//! (PERF: VFE vars/equations, vpstates, pstates; PMGR: I2C devices, power equations,
//! sensors, devices, policies) before its PWR_DEVICE copy-out, built from the VBIOS.
//!
//! Evidence: [O] — every mapping was matched against one adapter-board V100-SXM2-16GB's
//! stock super-surface (read back through BAR2 after a stock 580.178.04 init, in a VFIO
//! VM) and its VBIOS, not REA-confirmed against `nv-kernel.o_binary`. On that card all nine
//! groups are byte-identical to stock; several fields are [O] constants (marked).
//! [A]: the 0x27 header word 108000 is clock domain 0x17 in `_nv020519rm`.
//!
//! Also the twelve requests that send them (nine `BOARDOBJ_GRP_CMD` SETs, then the
//! PWR_DEVICE status copy-out stock sends to read power) and the copy-out's surface
//! region, so no recorded stock bytes are needed: see [`request_len`], [`request_byte`],
//! [`copy_out_byte`].
//!
//! Every VBIOS read is bounds-checked: a table this code does not understand yields
//! `None`, never a panic.

/// One group as stock sends it: board-object class, super-surface offset of the group,
/// and the length of the region stock's command covers (zero-filled before writing).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Group {
    pub class: u8,
    pub surface: u32,
    pub region: u32,
}

/// In stock command order (#1..#9 of the captured stream).
pub const GROUPS: [Group; 9] = [
    Group {
        class: 0x1c,
        surface: 0x1d_1130,
        region: 0x8410,
    },
    Group {
        class: 0x1b,
        surface: 0x1c_0200,
        region: 0x1_0f30,
    },
    Group {
        class: 0x19,
        surface: 0x1a_23b0,
        region: 0x1_de50,
    },
    Group {
        class: 0x1a,
        surface: 0x15_a2a0,
        region: 0x4_8110,
    },
    Group {
        class: 0x2a,
        surface: 0x01_b6e0,
        region: 0x210,
    },
    Group {
        class: 0x26,
        surface: 0x01_b0d0,
        region: 0x610,
    },
    Group {
        class: 0x27,
        surface: 0x01_32b0,
        region: 0x7e20,
    },
    Group {
        class: 0x28,
        surface: 0x02_03b0,
        region: 0x3240,
    },
    Group {
        class: 0x29,
        surface: 0x01_bcf0,
        region: 0x46c0,
    },
];

/// A VBIOS image with its BIT 'P' (v2) data located.
#[derive(Clone, Copy)]
pub struct Vbios<'a> {
    rom: &'a [u8],
    p: usize,
    /// The 'P' token's declared data size: slots at or past it are absent.
    p_len: usize,
    /// Pointers above `base` (the legacy image length) live in the extended image: add
    /// `expansion` (`gr_level::vbios_expansion`; strict `>` as in `gr_level::vbios_overrides`).
    base: u32,
    expansion: u32,
}

impl<'a> Vbios<'a> {
    /// `bit`: offset of the BIT header (`rom_bit::locate`).
    pub fn new(rom: &'a [u8], bit: u32, base: u32, expansion: u32) -> Option<Self> {
        let bit = bit as usize;
        let header_size = usize::from(*rom.get(bit + 8)?);
        let token_size = usize::from(*rom.get(bit + 9)?);
        let tokens = usize::from(*rom.get(bit + 10)?);
        if !(6..8).contains(&token_size) {
            return None;
        }
        let mut i = 0;
        while i < tokens {
            let t = bit + header_size + token_size * i;
            if *rom.get(t)? == 0x50 && *rom.get(t + 1)? == 2 {
                // BIT token: id, version, data size (u16), data pointer (u16).
                let size = usize::from(u16::from_le_bytes([*rom.get(t + 2)?, *rom.get(t + 3)?]));
                let data = usize::from(u16::from_le_bytes([*rom.get(t + 4)?, *rom.get(t + 5)?]));
                return Some(Self {
                    rom,
                    p: data,
                    p_len: size,
                    base,
                    expansion,
                });
            }
            i += 1;
        }
        None
    }

    fn b(&self, at: usize) -> Option<u8> {
        self.rom.get(at).copied()
    }
    fn u16(&self, at: usize) -> Option<u16> {
        Some(u16::from_le_bytes([self.b(at)?, self.b(at + 1)?]))
    }
    fn u32(&self, at: usize) -> Option<u32> {
        Some(u32::from_le_bytes([
            self.b(at)?,
            self.b(at + 1)?,
            self.b(at + 2)?,
            self.b(at + 3)?,
        ]))
    }
    fn remap(&self, pointer: u32) -> Option<usize> {
        let p = if pointer <= self.base {
            pointer
        } else {
            pointer.checked_add(self.expansion)?
        };
        let p = p as usize;
        (p < self.rom.len()).then_some(p)
    }
    /// BIT 'P' table pointer at `slot` (byte offset into the 'P' data). A slot outside
    /// the token's declared data size is absent, not read from whatever follows it.
    fn table(&self, slot: usize) -> Option<usize> {
        if slot.checked_add(4)? > self.p_len {
            return None;
        }
        self.remap(self.u32(self.p + slot)?)
    }
    fn dcb_i2c_devices(&self) -> Option<usize> {
        let dcb = usize::from(self.u16(0x36)?);
        Some(usize::from(self.u16(dcb + 0x12)?))
    }
}

/// Bounds-checked byte writer over one group region.
struct Out<'s, S: FnMut(u32, u8)> {
    sink: &'s mut S,
    len: u32,
}
impl<S: FnMut(u32, u8)> Out<'_, S> {
    fn u8(&mut self, at: usize, v: u8) -> Option<()> {
        let at = u32::try_from(at).ok()?;
        if at >= self.len {
            return None;
        }
        (self.sink)(at, v);
        Some(())
    }
    fn u16(&mut self, at: usize, v: u16) -> Option<()> {
        let b = v.to_le_bytes();
        self.u8(at, b[0])?;
        self.u8(at + 1, b[1])
    }
    fn u32(&mut self, at: usize, v: u32) -> Option<()> {
        let b = v.to_le_bytes();
        let mut i = 0;
        while i < 4 {
            self.u8(at + i, b[i])?;
            i += 1;
        }
        Some(())
    }
    fn u64(&mut self, at: usize, v: u64) -> Option<()> {
        self.u32(at, v as u32)?;
        self.u32(at + 4, (v >> 32) as u32)
    }
    /// Copy `n` VBIOS bytes from `from` to `at`.
    fn copy(&mut self, at: usize, vb: &Vbios<'_>, from: usize, n: usize) -> Option<()> {
        let mut i = 0;
        while i < n {
            self.u8(at + i, vb.b(from + i)?)?;
            i += 1;
        }
        Some(())
    }
    fn e32_header(&mut self, class: u8, count: u16, mask: u32, byte6: u16) -> Option<()> {
        self.u32(0, 0x01 | 0xff << 8 | u32::from(class) << 16)?;
        self.u16(4, count)?;
        self.u16(6, byte6)?;
        self.u32(8, mask)
    }
    fn mask_bits(&mut self, at: usize, n: usize) -> Option<()> {
        let mut i = 0;
        while i < n {
            let byte = at + i / 8;
            let mut v = 0u8;
            let mut j = i;
            while j < n && j / 8 == i / 8 {
                v |= 1 << (j % 8);
                j += 1;
            }
            self.u8(byte, v)?;
            i = j;
        }
        Some(())
    }
}

/// Writes group `index` (into `GROUPS`) as (offset within the group, byte) pairs. The
/// caller zero-fills `GROUPS[index].region` first; only fields are written. A byte may be
/// written more than once; the last write is the value. `None`: the VBIOS has a shape
/// this code does not handle (the region may then be partly written).
pub fn emit<S: FnMut(u32, u8)>(vb: &Vbios<'_>, index: usize, sink: &mut S) -> Option<()> {
    let g = GROUPS.get(index)?;
    let mut o = Out {
        sink,
        len: g.region,
    };
    match g.class {
        0x1c => pstate(vb, &mut o),
        0x1b => vpstate(vb, &mut o),
        0x19 => vfe_var(vb, &mut o),
        0x1a => vfe_equ(vb, &mut o),
        0x2a => i2c_dev(vb, &mut o),
        0x26 => pwr_equation(vb, &mut o),
        0x27 => pwr_sensor(vb, &mut o),
        0x28 => pwr_device(vb, &mut o),
        0x29 => pwr_policy(vb, &mut o),
        _ => None,
    }
}

// ------------------------------------------------------------------- VFE (P slot 0x20)

struct Vfe {
    at: usize,
    hdr: usize,
    var_sz: usize,
    var_n: usize,
    equ_sz: usize,
    equ_n: usize,
    /// Equations up to the first type-0 entry.
    ne: usize,
}

fn vfe(vb: &Vbios<'_>) -> Option<Vfe> {
    let at = vb.table(0x20)?;
    let mut v = Vfe {
        at,
        hdr: usize::from(vb.b(at + 1)?),
        var_sz: usize::from(vb.b(at + 2)?),
        var_n: usize::from(vb.b(at + 3)?),
        equ_sz: usize::from(vb.b(at + 4)?),
        equ_n: usize::from(vb.b(at + 5)?),
        ne: 0,
    };
    if v.var_sz < 22 || v.equ_sz < 24 || v.var_n > 16 {
        return None;
    }
    // [O] stock's count is every non-zero entry, and the serializers index entries
    // 0..count, which is only right for a table with no type-0 gaps (as on the reference
    // VBIOS). How stock lays out a sparse table is unknown, so refuse one. The dependency
    // masks are 64-bit.
    v.ne = contiguous_count(v.equ_n, |k| vb.b(v.equ(k)))?;
    if v.ne > 64 || contiguous_count(v.var_n, |k| vb.b(v.var(k))).is_none() {
        return None;
    }
    Some(v)
}
/// Number of leading non-zero type bytes among `n` entries; None if a non-zero entry
/// follows a zero one (a sparse table) or a read is out of bounds.
fn contiguous_count(n: usize, ty: impl Fn(usize) -> Option<u8>) -> Option<usize> {
    let mut count = 0;
    let mut gap = false;
    let mut k = 0;
    while k < n {
        if ty(k)? == 0 {
            gap = true;
        } else if gap {
            return None;
        } else {
            count += 1;
        }
        k += 1;
    }
    Some(count)
}

impl Vfe {
    fn var(&self, i: usize) -> usize {
        self.at + self.hdr + i * self.var_sz
    }
    fn equ(&self, i: usize) -> usize {
        self.at + self.hdr + self.var_n * self.var_sz + i * self.equ_sz
    }
}

/// Variables reading variable x (types 5/6 read bytes 9 and 10), transitively, incl. x.
fn var_dependents(vb: &Vbios<'_>, f: &Vfe, x: usize) -> Option<u32> {
    let mut s = 1u32 << x;
    let mut changed = true;
    while changed {
        changed = false;
        let mut i = 0;
        while i < f.var_n {
            let v = f.var(i);
            let t = vb.b(v)?;
            if s & (1 << i) == 0 && (t == 5 || t == 6) {
                let (a, b) = (u32::from(vb.b(v + 9)?), u32::from(vb.b(v + 10)?));
                if (a < 32 && s & (1 << a) != 0) || (b < 32 && s & (1 << b) != 0) {
                    s |= 1 << i;
                    changed = true;
                }
            }
            i += 1;
        }
    }
    Some(s)
}

/// A quadratic's `next` byte links a summed chain: the chain from i as a mask.
fn eq_chain(vb: &Vbios<'_>, f: &Vfe, mut i: usize) -> Option<u64> {
    let mut m = 0u64;
    while i < f.ne && m & (1 << i) == 0 {
        m |= 1 << i;
        let e = f.equ(i);
        let next = vb.b(e + 2)?;
        if vb.b(e)? == 1 && next != 0xff {
            i = usize::from(next);
        } else {
            break;
        }
    }
    Some(m)
}

/// Equations reading a variable of `vars` directly (types 1/3, byte 1), or a min/max/
/// compare whose referenced equation's chain contains one.
fn eq_dependents(vb: &Vbios<'_>, f: &Vfe, vars: u32) -> Option<u64> {
    let mut d = 0u64;
    let mut i = 0;
    while i < f.ne {
        let e = f.equ(i);
        let t = vb.b(e)?;
        let var = u32::from(vb.b(e + 1)?);
        if (t == 1 || t == 3) && var < 32 && vars & (1 << var) != 0 {
            d |= 1 << i;
        }
        i += 1;
    }
    let mut changed = true;
    while changed {
        changed = false;
        let mut i = 0;
        while i < f.ne {
            let e = f.equ(i);
            let refs = match vb.b(e)? {
                2 => Some((vb.b(e + 11)?, vb.b(e + 12)?)),
                3 => Some((vb.b(e + 15)?, vb.b(e + 16)?)),
                _ => None,
            };
            if d & (1 << i) == 0 {
                if let Some((a, b)) = refs {
                    let mut hit = false;
                    for r in [usize::from(a), usize::from(b)] {
                        if r < f.ne && eq_chain(vb, f, r)? & d != 0 {
                            hit = true;
                        }
                    }
                    if hit {
                        d |= 1 << i;
                        changed = true;
                    }
                }
            }
            i += 1;
        }
    }
    Some(d)
}

/// GV100 fuse id -> (bitfield word = width << 8 | shift, register). [O] only the ids this
/// VBIOS uses; an unknown id refuses the group.
const FUSE: [(u8, u32, u32); 6] = [
    (0x07, 0x0b00, 0x214a8),
    (0x08, 0x0200, 0x214a0),
    (0x09, 0x0b00, 0x212d4),
    (0x0a, 0x0200, 0x214a4),
    (0x0e, 0x0300, 0x216ec),
    (0x0f, 0x0504, 0x216ec),
];

fn fuse(id: u8) -> Option<(u32, u32)> {
    let mut i = 0;
    while i < FUSE.len() {
        if FUSE[i].0 == id {
            return Some((FUSE[i].1, FUSE[i].2));
        }
        i += 1;
    }
    None
}

fn vfe_var<S: FnMut(u32, u8)>(vb: &Vbios<'_>, o: &mut Out<'_, S>) -> Option<()> {
    let f = vfe(vb)?;
    const HDR: usize = 0x30;
    const STRIDE: usize = 0x1e0;
    let mut n = 0usize;
    let mut i = 0;
    while i < f.var_n {
        if vb.b(f.var(i))? != 0 {
            n += 1;
        }
        i += 1;
    }
    o.u32(0, 0x02 | 0xff << 8 | 0x19 << 16)?;
    o.u32(4, n as u32)?;
    o.mask_bits(8, n)?;
    o.u8(0x28, vb.b(f.at + 6)?)?;
    let mut i = 0;
    while i < f.var_n {
        let v = f.var(i);
        let t = vb.b(v)?;
        if t == 0 {
            i += 1;
            continue;
        }
        let e = HDR + i * STRIDE;
        let pmu_type = match t {
            0x02 => 9,
            0x03 => 8,
            0x04 => 7,
            0x05 => 2,
            0x06 => 3,
            _ => 0,
        };
        o.u32(e, pmu_type)?;
        o.copy(e + 4, vb, v + 1, 8)?;
        if t != 5 && t != 6 {
            let deps = var_dependents(vb, &f, i)?;
            o.u16(e + 0x0c, deps as u16)?;
            o.u64(e + 0x2c, eq_dependents(vb, &f, deps)?)?;
        }
        if t == 0x03 {
            o.u8(e + 0x13c, vb.b(v + 9)?)?;
            o.u32(e + 0x140, u32::from(vb.b(v + 10)?) << 5)?;
            o.u32(e + 0x144, u32::from(vb.b(v + 11)?) << 5)?;
            o.u32(e + 0x14c, 0x9600)?; // [O] constant, unexplained
        }
        if t == 0x05 || t == 0x06 {
            o.u8(e + 0x130, vb.b(v + 9)?)?;
            o.u8(e + 0x131, vb.b(v + 10)?)?;
        }
        if t == 0x04 {
            o.u16(e + 0x148, vb.u16(v + 13)?)?;
            o.u8(e + 0x14d, vb.b(v + 11)?)?;
            if vb.b(v + 12)? & 0x02 != 0 {
                o.u8(e + 0x144, 1)?;
                o.u8(e + 0x14c, 1)?;
            }
            o.u8(e + 0x14f, 1)?;
            o.u32(e + 0x154, vb.u32(v + 17)?)?;
            let (a, b) = (vb.b(v + 9)?, vb.b(v + 10)?);
            o.u8(e + 0x15c, a)?;
            o.u8(e + 0x15d, b)?;
            for (slot, id) in [(0x160usize, a), (0x1a0, b)] {
                let (word, reg) = fuse(id)?;
                o.u32(e + slot, 1)?;
                o.u32(e + slot + 4, 1)?;
                o.u32(e + slot + 8, word)?;
                o.u32(e + slot + 12, reg)?;
            }
        }
        i += 1;
    }
    Some(())
}

fn vfe_equ<S: FnMut(u32, u8)>(vb: &Vbios<'_>, o: &mut Out<'_, S>) -> Option<()> {
    let f = vfe(vb)?;
    const HDR: usize = 0x110;
    const STRIDE: usize = 0x90;
    o.u32(0, 0x05 | 0xff << 8 | 0x1a << 16)?;
    o.u32(4, f.ne as u32)?; // count includes the unsent type-4 entries [O]
    let mut mask = [0u8; 8];
    let mut i = 0;
    while i < f.ne {
        let v = f.equ(i);
        let t = vb.b(v)?;
        let pmu_type = match t {
            0x01 => 3,
            0x02 => 2,
            0x03 => 1,
            _ => {
                i += 1;
                continue;
            }
        };
        mask[i / 8] |= 1 << (i % 8);
        let e = HDR + i * STRIDE;
        o.u32(e, pmu_type)?;
        o.u16(e + 4, u16::from(vb.b(v + 1)?))?;
        let next = vb.b(v + 2)?;
        o.u16(
            e + 6,
            if next == 0xff {
                0xffff
            } else {
                u16::from(next)
            },
        )?;
        o.u8(e + 8, vb.b(v + 23)?)?;
        o.copy(e + 0x0c, vb, v + 3, 8)?;
        match t {
            0x01 => o.copy(e + 0x18, vb, v + 11, 12)?,
            0x02 => {
                o.u8(e + 0x18, vb.b(v + 13)? & 1)?;
                o.u16(e + 0x1a, u16::from(vb.b(v + 11)?))?;
                o.u16(e + 0x1c, u16::from(vb.b(v + 12)?))?;
            }
            _ => {
                o.u8(e + 0x18, vb.b(v + 17)?)?;
                o.u16(e + 0x1a, u16::from(vb.b(v + 15)?))?;
                o.u16(e + 0x1c, u16::from(vb.b(v + 16)?))?;
                o.copy(e + 0x20, vb, v + 11, 4)?;
            }
        }
        i += 1;
    }
    let mut k = 0;
    while k < 8 {
        o.u8(8 + k, mask[k])?;
        k += 1;
    }
    Some(())
}

// ------------------------------------------------------------------- PERF

fn vpstate<S: FnMut(u32, u8)>(vb: &Vbios<'_>, o: &mut Out<'_, S>) -> Option<()> {
    let t = vb.table(0x38)?;
    const HDR: usize = 0x40;
    const STRIDE: usize = 0x110;
    let (hs, es, n, ss, sn) = (
        usize::from(vb.b(t + 1)?),
        usize::from(vb.b(t + 2)?),
        usize::from(vb.b(t + 3)?),
        usize::from(vb.b(t + 4)?),
        usize::from(vb.b(t + 5)?),
    );
    if ss < 4 || sn > 32 {
        return None;
    }
    o.u32(0, 0x02 | 0x03 << 8 | 0x1b << 16)?; // E255; byte 1 = 3 here [O]
    o.u32(4, n as u32)?;
    o.mask_bits(8, n)?;
    // [O] AMBIGUOUS named-vpstate array (16 x u8 at +0x28, 0xff = unset), see the tool.
    let mut k = 0;
    while k < 16 {
        let v = match k {
            0 => vb.b(t + 8)?,
            2 => vb.b(t + 7)?,
            15 => vb.b(t + 9)?,
            1 | 3 | 9 => vb.b(t + 6)?,
            _ => 0xff,
        };
        o.u8(0x28 + k, v)?;
        k += 1;
    }
    o.u8(0x38, n as u8)?;
    let mut rec = t + hs;
    let mut i = 0;
    while i < n {
        let e = HDR + i * STRIDE;
        o.u32(e, 3)?;
        let mut mask = 0u32;
        let mut d = 0;
        while d < sn {
            let sub = vb.u32(rec + es + d * ss)?;
            if sub != 0 {
                mask |= 1 << d;
                let (f, lo) = (sub & 0xfff, (sub >> 14) & 0x7ff);
                o.u32(e + 0x0c + d * 8, lo << 16 | f)?;
                o.u32(e + 0x10 + d * 8, f << 16 | f)?;
            }
            d += 1;
        }
        o.u32(e + 8, mask)?;
        rec += es + ss * sn;
        i += 1;
    }
    Some(())
}

fn pstate<S: FnMut(u32, u8)>(vb: &Vbios<'_>, o: &mut Out<'_, S>) -> Option<()> {
    let t = vb.table(0x00)?;
    const HDR: usize = 0x10;
    const STRIDE: usize = 0x420;
    let (hs, bs, n, ss, sn) = (
        usize::from(vb.b(t + 1)?),
        usize::from(vb.b(t + 2)?),
        usize::from(vb.b(t + 3)?),
        usize::from(vb.b(t + 4)?),
        usize::from(vb.b(t + 5)?),
    );
    // Each sub-entry takes 12 bytes from +0x14 of its record: refuse a count that would
    // spill into the next record (the group-wide bounds check would not catch it).
    if bs < 3 || ss < 6 || n > 32 || 0x14 + sn * 12 > STRIDE {
        return None;
    }
    o.u32(0, 0x01 | 0x04 << 8 | 0x1c << 16)?; // E32; byte 1 = 4 here [O]
    o.u32(4, n as u32)?;
    let (mut mask, mut count, mut last) = (0u32, 0u8, 0xffu8);
    let mut rec = t + hs;
    let mut i = 0;
    while i < n {
        if vb.b(rec)? != 0xff {
            mask |= 1 << i;
            count += 1;
            last = i as u8;
            let e = HDR + i * STRIDE;
            o.u32(e, 3)?; // [O] type
            o.u32(e + 4, u32::from(vb.b(rec + 2)?))?;
            o.u32(e + 8, 0x480)?; // [O] constant, unexplained
            o.u32(e + 0x0c, 1)?; // [O] constant
            let mut d = 0;
            while d < sn {
                let sb = rec + bs + d * ss;
                let nom = u32::from(vb.u16(sb)?);
                let mm = vb.u32(sb + 2)?;
                if nom != 0 || mm != 0 {
                    let (lo, hi) = (mm & 0x3fff, (mm >> 14) & 0x3fff);
                    let k = if d < 8 { 1000 } else { 1 }; // [O] domain 8 is not a clock
                    o.u32(e + 0x14 + d * 12, nom * k)?;
                    o.u32(e + 0x18 + d * 12, lo * k)?;
                    o.u32(e + 0x1c + d * 12, hi * k)?;
                }
                d += 1;
            }
        }
        rec += bs + ss * sn;
        i += 1;
    }
    o.u32(8, mask)?;
    o.u8(0x0c, sn as u8)?;
    o.u8(0x0d, last)?; // [O] index of the (last) valid pstate
    o.u8(0x0e, count)
}

// ------------------------------------------------------------------- PMGR

fn i2c_dev<S: FnMut(u32, u8)>(vb: &Vbios<'_>, o: &mut Out<'_, S>) -> Option<()> {
    let t = vb.dcb_i2c_devices()?;
    let (hs, n, es) = (
        usize::from(vb.b(t + 1)?),
        usize::from(vb.b(t + 2)?),
        usize::from(vb.b(t + 3)?),
    );
    let (mut k, mut mask) = (0usize, 0u32);
    let mut i = 0;
    while i < n {
        let d = t + hs + i * es;
        let ty = vb.b(d)?;
        if ty != 0xff {
            if k >= 32 {
                return None;
            }
            let e = 0x10 + k * 0x10;
            o.u32(e, u32::from(ty))?; // device type (0x4e INA3221, 0x45 ...)
            o.u8(e + 5, k as u8)?;
            o.u16(e + 6, u16::from(vb.b(d + 1)?))?; // 8-bit I2C address
            o.u32(e + 8, 0xc28)?; // [O] constants, unexplained
            o.u32(e + 0x0c, 2)?;
            mask |= 1 << k;
            k += 1;
        }
        i += 1;
    }
    o.e32_header(0x2a, k as u16, mask, 2) // [O] byte 6 = 2
}

fn pwr_equation<S: FnMut(u32, u8)>(vb: &Vbios<'_>, o: &mut Out<'_, S>) -> Option<()> {
    let t = vb.table(0x40)?;
    let volt = vb.table(0x6c)?;
    let vmax = vb.u32(volt + usize::from(vb.b(volt + 1)?) + 12)?; // [O] volt device 0 max uV
    let (hs, es, n) = (
        usize::from(vb.b(t + 1)?),
        usize::from(vb.b(t + 2)?),
        usize::from(vb.b(t + 3)?),
    );
    if es < 25 || n > 32 {
        return None;
    }
    let mut mask = 0u32;
    let mut i = 0;
    while i < n {
        let v = t + hs + i * es;
        let ty = vb.b(v)?;
        if ty != 0 {
            mask |= 1 << i;
            let e = 0x10 + i * 0x30;
            o.u32(e, u32::from(ty) - 1)?;
            match ty {
                0x05 => {
                    o.copy(e + 6, vb, v + 1, 4)?;
                    o.copy(e + 0x0c, vb, v + 5, 20)?;
                }
                0x06 => o.copy(e + 8, vb, v + 5, 4)?,
                0x07 => {
                    o.copy(e + 8, vb, v + 5, 8)?;
                    o.u32(e + 0x10, u32::from(vb.u16(v + 13)?))?;
                    o.u32(e + 0x14, u32::from(vb.u16(v + 15)?))?;
                    o.copy(e + 0x18, vb, v + 17, 4)?;
                    o.u32(e + 0x1c, vmax)?;
                }
                _ => {}
            }
        }
        i += 1;
    }
    o.e32_header(0x26, mask.count_ones() as u16, mask, 0)
}

fn pwr_sensor<S: FnMut(u32, u8)>(vb: &Vbios<'_>, o: &mut Out<'_, S>) -> Option<()> {
    let t = vb.table(0x28)?;
    let i2c = vb.dcb_i2c_devices()?;
    let (ihs, in_, ies) = (
        usize::from(vb.b(i2c + 1)?),
        usize::from(vb.b(i2c + 2)?),
        usize::from(vb.b(i2c + 3)?),
    );
    let (hs, es, n) = (
        usize::from(vb.b(t + 1)?),
        usize::from(vb.b(t + 2)?),
        usize::from(vb.b(t + 3)?),
    );
    if es < 13 || n > 32 {
        return None;
    }
    let mut mask = 0u32;
    let mut i = 0;
    while i < n {
        let v = t + hs + i * es;
        let ty = vb.b(v)?;
        if ty != 0 {
            mask |= 1 << i;
            let e = 0x20 + i * 0x3f0;
            match ty {
                0x01 => {
                    // I2C sensor: PMU type = the I2C device's type (0x4e INA3221).
                    let dev = usize::from(vb.b(v + 1)?);
                    if dev >= in_ {
                        return None;
                    }
                    o.u32(e, u32::from(vb.b(i2c + ihs + dev * ies)?))?;
                    o.u32(e + 4, 0x1000)?;
                    // Three INA3221 channel records at +0x0e + 4c: u16 1 ([O] constant),
                    // then VBIOS bytes 5+2c / 6+2c; config word (VBIOS 11..12) at +0x1a.
                    // The PMU constructor (fw ~0x1165f) reads exactly these u16 offsets.
                    let mut c = 0;
                    while c < 3 {
                        o.u16(e + 0x0e + 4 * c, 1)?;
                        o.copy(e + 0x10 + 4 * c, vb, v + 5 + 2 * c, 2)?;
                        c += 1;
                    }
                    o.copy(e + 0x1a, vb, v + 11, 2)?;
                    // [O] stock 0x1000 (FXP4.12 1.0); [D] PMU firmware 0x116c8 executes
                    // `exit` (halts) when this u16 is zero. Source field still unknown.
                    o.u16(e + 0x24, 0x1000)?;
                }
                0x02 => {
                    o.u32(e, u32::from(vb.b(v + 1)?))?; // [O] ambiguous
                    o.u32(e + 4, 0x1000)?;
                    // [O] AMBIGUOUS on one card: +0x0c = vb[2], +0x0e = vb[12], +0x10 =
                    // vb[10], +0x14 = 0xa00007ef (not in the VBIOS), +0x20 = 0x1000,
                    // +0x30 = 0xff.
                    o.u8(e + 0x0c, vb.b(v + 2)?)?;
                    o.u8(e + 0x0e, vb.b(v + 12)?)?;
                    o.u8(e + 0x10, vb.b(v + 10)?)?;
                    o.u32(e + 0x14, 0xa000_07ef)?;
                    o.u32(e + 0x20, 0x1000)?;
                    o.u8(e + 0x30, 0xff)?;
                }
                _ => {}
            }
        }
        i += 1;
    }
    o.e32_header(0x27, n as u16, mask, 0)?;
    o.u32(0x0c, 1)?; // [O] constant
    o.u32(0x10, 108_000) // [A] _nv020519rm: clock domain 0x17 -> 108000 kHz
}

/// The PWR_DEVICE table (BIT 'P' slot 0x3c) as both the SET group and the copy-out
/// region read it, so the two cannot disagree: `mask` = devices of type 1 or 2,
/// `smask` / `top` = the inputs of the type-2 devices and the highest input index + 1.
struct PwrDevices {
    t: usize,
    hs: usize,
    es: usize,
    n: usize,
    rel_es: usize,
    rel_n: usize,
    mask: u32,
    phys_mask: u32,
    smask: u32,
    top: u16,
    has_rel_table: bool,
    /// True when the sub-group entries are safe to emit (always true when backed by a
    /// VBIOS `PWR_CHRELATIONSHIP` table; for synthetic tables without one, true only
    /// when type-2 `(a, b)` input pairs do not collide).
    subgroup_safe: bool,
}

fn pwr_devices(vb: &Vbios<'_>) -> Option<PwrDevices> {
    let t = vb.table(0x3c)?;
    let (hs, es, n) = (
        usize::from(vb.b(t + 1)?),
        usize::from(vb.b(t + 2)?),
        usize::from(vb.b(t + 3)?),
    );
    if hs < 4 || es < 16 || n > 32 {
        return None;
    }
    let (rel_es, rel_n) = if hs >= 6 {
        (usize::from(vb.b(t + 4)?), usize::from(vb.b(t + 5)?))
    } else {
        (0, 0)
    };
    if rel_n > 32 {
        return None;
    }

    let (mut mask, mut phys_mask) = (0u32, 0u32);
    let mut i = 0;
    while i < n {
        let v = t + hs + i * es;
        match vb.b(v)? {
            0x01 => {
                mask |= 1 << i;
                phys_mask |= 1 << i;
            }
            0x02 => {
                mask |= 1 << i;
                let (a, b) = (vb.b(v + 14)?, vb.b(v + 15)?);
                if a >= 32 || b >= 32 {
                    return None;
                }
            }
            _ => {}
        }
        i += 1;
    }

    // Power Topology Table 2.0 (`6b` header + `n` channels + `rel_n` `2b1d` relationships).
    // When `rel_es >= 6 && rel_n > 0`, the sub-group at `0x30 + 32*0x150` is populated
    // directly from the VBIOS PWR_CHRELATIONSHIP entries (`type`, `chIdx`, `weight`).
    let (mut smask, mut top) = (0u32, 0u16);
    let has_rel_table = rel_es >= 6 && rel_n > 0;
    let mut subgroup_safe = true;
    if has_rel_table {
        let rel_base = t + hs + n * es;
        let mut j = 0;
        while j < rel_n {
            let r = rel_base + j * rel_es;
            let ty = vb.b(r)?;
            // Bounds-check the full 6-byte `2b1d` entry here so `pwr_device_status_shape`
            // and `pwr_device` agree on truncated ROMs.
            let ch = vb.b(r + 1)?;
            let _weight = vb.u32(r + 2)?;
            match ty {
                0 => {}
                1 => {
                    if ch >= 32 {
                        return None;
                    }
                    smask |= 1 << j;
                    top = (j as u16) + 1;
                }
                _ => return None,
            }
            j += 1;
        }
    } else {
        // Fallback for synthetic VBIOS tables without a trailing relationship section:
        // derive sub-group indices from type-2 `(first, last)` pairs only when disjoint.
        // If two type-2 devices share an input, skip emitting colliding sub-group entries.
        let mut claimed = [false; 32];
        let mut i = 0;
        while i < n {
            let v = t + hs + i * es;
            if vb.b(v)? == 0x02 {
                let (a, b) = (vb.b(v + 14)?, vb.b(v + 15)?);
                if claimed[a as usize] || claimed[b as usize] {
                    subgroup_safe = false;
                }
                claimed[a as usize] = true;
                claimed[b as usize] = true;
                smask |= 1 << a | 1 << b;
                top = top.max(u16::from(a) + 1).max(u16::from(b) + 1);
            }
            i += 1;
        }
        if !subgroup_safe {
            smask = 0;
            top = 0;
        }
    }

    Some(PwrDevices {
        t,
        hs,
        es,
        n,
        rel_es,
        rel_n,
        mask,
        phys_mask,
        smask,
        top,
        has_rel_table,
        subgroup_safe,
    })
}

fn pwr_device<S: FnMut(u32, u8)>(vb: &Vbios<'_>, o: &mut Out<'_, S>) -> Option<()> {
    let d = pwr_devices(vb)?;

    // Build direct relationship channel indices for computing transitive `dependentChMask`
    // (`+0x20`) of type-2 (SUMMATION) channels, matching stock 580.178.04 capture.
    let mut rel_ch = [0xffu8; 32];
    if d.has_rel_table {
        let rel_base = d.t + d.hs + d.n * d.es;
        let mut j = 0;
        while j < d.rel_n {
            let r = rel_base + j * d.rel_es;
            if vb.b(r)? != 0 {
                rel_ch[j] = vb.b(r + 1)?;
            }
            j += 1;
        }
    }
    let mut dep_mask = [0u32; 32];
    if d.has_rel_table {
        let mut i = 0;
        while i < d.n {
            let v = d.t + d.hs + i * d.es;
            if vb.b(v)? == 0x02 {
                let (first, last) = (usize::from(vb.b(v + 14)?), usize::from(vb.b(v + 15)?));
                let mut j = first;
                while j <= last && j < d.rel_n {
                    if rel_ch[j] < 32 {
                        dep_mask[i] |= 1u32 << rel_ch[j];
                    }
                    j += 1;
                }
            }
            i += 1;
        }
        // Transitive closure until fixed point (bounded by channel count `d.n`).
        let mut pass = 0;
        while pass < d.n {
            let mut changed = false;
            let mut i = 0;
            while i < d.n {
                let mut m = dep_mask[i];
                let mut c = 0;
                while c < d.n {
                    if (m & (1u32 << c)) != 0 {
                        m |= dep_mask[c];
                    }
                    c += 1;
                }
                if m != dep_mask[i] {
                    dep_mask[i] = m;
                    changed = true;
                }
                i += 1;
            }
            if !changed {
                break;
            }
            pass += 1;
        }
    }

    let mut i = 0;
    while i < d.n {
        let v = d.t + d.hs + i * d.es;
        let ty = vb.b(v)?;
        if d.mask & 1 << i != 0 {
            let e = 0x30 + i * 0x150;
            o.u32(e, if ty == 0x01 { 3 } else { 1 })?;
            o.u32(e + 4, u32::from(vb.b(v + 1)?))?;
            o.u32(e + 0x0c, u32::from(vb.u16(v + 6)?))?;
            o.u32(e + 0x18, 0x1000)?; // FXP4.12 1.0 (+0x1c is 0 in stock V100 PCIe capture)
            o.u8(e + 0x30, vb.b(v + 14)?)?;
            o.u8(e + 0x31, vb.b(v + 15)?)?;
            if ty == 0x02 {
                let dm = if d.has_rel_table { dep_mask[i] } else { 3 };
                o.u32(e + 0x20, dm)?;
            }
        }
        i += 1;
    }

    o.e32_header(0x28, pwr_device_slots(d.mask), d.mask, 0)?;
    // Header extras verified against stock 580.178.04 super-surface captures (`0x203b0`):
    // +0x0c = 2 (PWR_MONITOR_TYPE_2X), +0x12 = 100 (samplingPeriodms), +0x14 = 1,
    // +0x18 = physicalChannelMask (type-1 channels: 0x03 SXM2, 0x833c PCIe),
    // +0x1c = low-8 channel mask (`d.mask & 0xff`: 0x83 SXM2, 0xff PCIe), +0x20..+0x24 = 5x 0xff.
    o.u32(0x0c, 2)?;
    o.u16(0x12, 100)?;
    o.u32(0x14, 1)?;
    o.u32(0x18, d.phys_mask)?;
    o.u32(0x1c, d.mask & 0xff)?;
    let mut k = 0;
    while k < 5 {
        o.u8(0x20 + k, 0xff)?;
        k += 1;
    }

    // Sub-group after the 32 channel slots (`0x30 + 32*0x150 = 0x2a30`, surface `0x22de0`):
    // PWR_CHRELATIONSHIP table. Stock 580.178.04 populates it from the VBIOS relationship
    // entries (`2b1d`: u8 type, u8 chIdx, i32 weight FXP4.12); PMU firmware 0x17a0f/0x17b3a
    // halts if this header (`01 ff ff 00`) is missing.
    let sub = 0x30 + 32 * 0x150;
    if d.has_rel_table {
        let rel_base = d.t + d.hs + d.n * d.es;
        let mut j = 0;
        while j < d.rel_n {
            let r = rel_base + j * d.rel_es;
            if vb.b(r)? == 1 {
                let ch = u32::from(vb.b(r + 1)?);
                let weight = vb.u32(r + 2)?;
                o.u32(sub + 0x10 + j * 0x40 + 4, ch)?;
                o.u32(sub + 0x10 + j * 0x40 + 8, weight)?;
            }
            j += 1;
        }
    } else if d.subgroup_safe {
        let mut i = 0;
        while i < d.n {
            let v = d.t + d.hs + i * d.es;
            if vb.b(v)? == 0x02 {
                let (a, b) = (usize::from(vb.b(v + 14)?), usize::from(vb.b(v + 15)?));
                o.u32(sub + 0x10 + a * 0x40 + 4, 1)?;
                o.u32(sub + 0x10 + a * 0x40 + 8, 0xffff_f000)?;
                o.u32(sub + 0x10 + b * 0x40 + 8, 0x1000)?;
            }
            i += 1;
        }
    }
    o.u32(sub, 0x01 | 0xff << 8 | 0xff << 16)?;
    o.u16(sub + 4, d.top)?;
    o.u32(sub + 8, d.smask)
}

/// Reads the Total GPU Power (TGP) policy envelope `(min_mw, rated_mw, max_mw)` from the
/// VBIOS Power Policy Table 3.x (BIT `'P'` slot `0x2c`, header `+0x0a` = `tgpPolicyIdx`,
/// entry `+2/+6/+10` = `limitMin` / `limitRated` / `limitMax` in mW).
///
/// Verified against stock 580.178.04 BAR2 super-surface capture on Tesla V100-PCIE-32GB
/// (`0x1bcf0`: `tgpPolicyIdx = 2`, `100_000 / 250_000 / 250_000` mW). Returns `None` if
/// the table is absent, `tgpPolicyIdx` is unset/out-of-range, or limits fail sanity bounds.
pub fn pwr_policy_tgp_limits(vb: &Vbios<'_>) -> Option<(u32, u32, u32)> {
    let t = vb.table(0x2c)?;
    let (hs, es, n) = (
        usize::from(vb.b(t + 1)?),
        usize::from(vb.b(t + 2)?),
        usize::from(vb.b(t + 3)?),
    );
    if hs <= 0x0a || es < 14 || n > 32 {
        return None;
    }
    let tgp_idx = usize::from(vb.b(t + 0x0a)?);
    if tgp_idx >= n {
        return None;
    }
    let v = t + hs + tgp_idx * es;
    let min_mw = vb.u32(v + 2)?;
    let rated_mw = vb.u32(v + 6)?;
    let max_mw = vb.u32(v + 10)?;
    if min_mw == 0 || min_mw > rated_mw || rated_mw > max_mw || max_mw > 1_000_000 {
        return None;
    }
    Some((min_mw, rated_mw, max_mw))
}

/// SKU-specific GV100 V/F, clock, and voltage envelope parsed directly from the card's own
/// VBIOS `BIT 'P'` tables (`VPSTATE` `0x38`, `PSTATE` `0x00`, `VOLT_DEVICE` `0x6c`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Gv100VbiosVfProfile {
    /// Factory boost GPC clock in MHz from VBIOS `VPSTATE` (`boost` / `ratedTdp` entry).
    pub boost_gpc_mhz: u32,
    /// Base GPC clock in MHz from VBIOS `VPSTATE` (`base` entry) or P0 nominal.
    pub base_gpc_mhz: u32,
    /// Minimum P-state GPC clock floor in MHz from VBIOS `PSTATE` (e.g. `135 MHz` P8 floor).
    pub min_gpc_mhz: u32,
    /// Factory boost GPC NAFLL NDIV (`boost_gpc_mhz * 2 / 15`), clamped to
    /// `[MIN_SAFE_GPC_NDIV, MAX_SAFE_GPC_NDIV]` (`74..=204`, `555..=1530 MHz`).
    pub boost_gpc_ndiv: u16,
    /// Safe LOGIC rail floor in uV, clamped `>= pmu_volt::MIN_SAFE_VOLT_UV` (`650 mV`).
    pub volt_min_uv: u32,
    /// Safe LOGIC rail ceiling in uV, clamped `<= pmu_volt::MAX_SAFE_VOLT_UV` (`1,050 mV`).
    pub volt_max_uv: u32,
}

/// Extracts [`Gv100VbiosVfProfile`] from a GV100 VBIOS `BIT 'P'` token (`VPSTATE` `0x38`,
/// `PSTATE` `0x00`, `VOLT_DEVICE` `0x6c`) with strict compile-time safety clamping so every
/// V100 SKU (SXM2 16/32 GB = 1530 MHz, PCIe 16/32 GB = 1380 MHz, Titan V = 1455 MHz,
/// Quadro GV100 = 1530 MHz safe cap) selects its own VBIOS V/F target automatically.
pub fn extract_vbios_vf_profile(vb: &Vbios<'_>) -> Option<Gv100VbiosVfProfile> {
    let mut boost_gpc_mhz = 0u32;
    let mut base_gpc_mhz = 0u32;
    if let Some(t) = vb.table(0x38) {
        let (hs, es, n, ss, sn) = (
            usize::from(vb.b(t + 1)?),
            usize::from(vb.b(t + 2)?),
            usize::from(vb.b(t + 3)?),
            usize::from(vb.b(t + 4)?),
            usize::from(vb.b(t + 5)?),
        );
        if hs >= 10 && ss >= 4 && (1..=32).contains(&sn) {
            let stride = es.checked_add(ss.checked_mul(sn)?)?;
            let read_vp_gpc = |idx: u8| -> Option<u32> {
                let i = usize::from(idx);
                if i >= n {
                    return None;
                }
                let rec = t.checked_add(hs)?.checked_add(i.checked_mul(stride)?)?;
                let sub = vb.u32(rec.checked_add(es)?)?;
                let mhz = sub & 0xfff;
                (300..=2_500).contains(&mhz).then_some(mhz)
            };
            let rated_idx = vb.b(t + 6)?;
            let boost_idx = vb.b(t + 7)?;
            let base_idx = vb.b(t + 8)?;
            boost_gpc_mhz = read_vp_gpc(boost_idx)
                .or_else(|| read_vp_gpc(rated_idx))
                .unwrap_or(0);
            base_gpc_mhz = read_vp_gpc(base_idx).unwrap_or(0);
        }
    }

    let mut min_gpc_mhz = u32::MAX;
    let mut max_pstate_gpc_mhz = 0u32;
    if let Some(t) = vb.table(0x00) {
        let (hs, bs, n, ss, sn) = (
            usize::from(vb.b(t + 1)?),
            usize::from(vb.b(t + 2)?),
            usize::from(vb.b(t + 3)?),
            usize::from(vb.b(t + 4)?),
            usize::from(vb.b(t + 5)?),
        );
        if bs >= 3 && ss >= 6 && sn >= 1 && n <= 32 {
            let stride = bs.checked_add(ss.checked_mul(sn)?)?;
            let mut i = 0usize;
            while i < n {
                let rec = t.checked_add(hs)?.checked_add(i.checked_mul(stride)?)?;
                if vb.b(rec)? != 0xff {
                    let sb = rec.checked_add(bs)?;
                    let nom = u32::from(vb.u16(sb)?);
                    let mm = vb.u32(sb + 2)?;
                    let lo = mm & 0x3fff;
                    let hi = (mm >> 14) & 0x3fff;
                    if lo >= 100 && lo < min_gpc_mhz {
                        min_gpc_mhz = lo;
                    }
                    if (300..=2_500).contains(&hi) && hi > max_pstate_gpc_mhz {
                        max_pstate_gpc_mhz = hi;
                    }
                    if base_gpc_mhz == 0 && (300..=2_500).contains(&nom) {
                        base_gpc_mhz = nom;
                    }
                }
                i += 1;
            }
        }
    }

    if boost_gpc_mhz == 0 {
        boost_gpc_mhz = max_pstate_gpc_mhz;
    }
    if boost_gpc_mhz < 555 {
        return None;
    }
    if base_gpc_mhz == 0 {
        base_gpc_mhz = boost_gpc_mhz.min(1_290);
    }
    if min_gpc_mhz == u32::MAX {
        min_gpc_mhz = 135;
    }

    let mut volt_min_uv = crate::gpu::pmu_volt::MIN_SAFE_VOLT_UV;
    let mut volt_max_uv = crate::gpu::pmu_volt::MAX_SAFE_VOLT_UV;
    if let Some(volt) = vb.table(0x6c) {
        if let (Some(hs), Some(es), Some(n)) = (vb.b(volt + 1), vb.b(volt + 2), vb.b(volt + 3)) {
            if usize::from(es) >= 16 && n >= 1 {
                let e0 = volt + usize::from(hs);
                if let (Some(vmin), Some(vmax)) = (vb.u32(e0 + 8), vb.u32(e0 + 12)) {
                    if vmin > 0 && vmax > vmin {
                        volt_min_uv = crate::gpu::pmu_volt::clamp_safe_volt_uv(vmin);
                        volt_max_uv = crate::gpu::pmu_volt::clamp_safe_volt_uv(vmax);
                        if volt_max_uv < volt_min_uv {
                            volt_max_uv = crate::gpu::pmu_volt::MAX_SAFE_VOLT_UV;
                        }
                    }
                }
            }
        }
    }

    let raw_ndiv = ((boost_gpc_mhz.saturating_mul(2)).saturating_add(7)) / 15;
    let boost_gpc_ndiv = raw_ndiv.clamp(
        u32::from(crate::gpu::gv100_p0_boost::MIN_SAFE_GPC_NDIV),
        u32::from(crate::gpu::gv100_p0_boost::MAX_SAFE_GPC_NDIV),
    ) as u16;

    Some(Gv100VbiosVfProfile {
        boost_gpc_mhz,
        base_gpc_mhz,
        min_gpc_mhz,
        boost_gpc_ndiv,
        volt_min_uv,
        volt_max_uv,
    })
}

fn pwr_policy<S: FnMut(u32, u8)>(vb: &Vbios<'_>, o: &mut Out<'_, S>) -> Option<()> {
    let t = vb.table(0x2c)?;
    let (hs, es, n) = (
        usize::from(vb.b(t + 1)?),
        usize::from(vb.b(t + 2)?),
        usize::from(vb.b(t + 3)?),
    );
    if es < 42 || n > 32 {
        return None;
    }
    let mut mask = 0u32;
    let mut i = 0;
    while i < n {
        let v = t + hs + i * es;
        let ty = vb.b(v)?;
        let (pmu_type, b5) = match ty {
            0x0a => (0x0b, 3),
            0x04 => (0x03, 1),
            _ => {
                i += 1;
                continue;
            }
        };
        mask |= 1 << i;
        let e = 0xa0 + i * 0x1e0;
        o.u32(e, pmu_type)?;
        o.u8(e + 4, vb.b(v + 1)?)?;
        o.u8(e + 5, b5)?;
        o.u8(e + 7, vb.b(v + 41)?)?;
        o.copy(e + 8, vb, v + 2, 12)?; // min / rated / max limit (mW)
        o.u32(e + 0x14, 0xffff_ffff)?;
        o.u32(e + 0x18, 0xffff_ffff)?;
        o.u32(e + 0x1c, 0x100)?;
        o.u32(e + 0x20, vb.u32(v + 6)?)?;
        o.u32(e + 0x24, vb.u32(v + 10)?)?;
        o.u32(e + 0x28, 0xfe)?;
        o.u32(e + 0x2c, vb.u32(v + 10)?)?;
        o.u32(e + 0x68, 0x100)?;
        o.u32(e + 0x6c, 0xffff_ffff)?;
        o.u32(e + 0x74, 0xfe)?;
        o.u32(e + 0x78, 0xffff_ffff)?;
        if ty == 0x0a {
            o.u8(e + 0xd2, vb.b(v + 21)?)?;
            o.u8(e + 0xd5, vb.b(v + 18)?)?;
            o.u8(e + 0xd7, vb.b(v + 15)?)?;
            o.copy(e + 0xd8, vb, v + 16, 2)?;
            o.u32(e + 0xe4, 0x94)?; // [O]
            o.u16(e + 0xe8, 1)?;
            o.u16(e + 0xea, 0xffff)?;
        } else {
            o.u8(e + 0xc9, 1)?;
            o.u8(e + 0xca, vb.b(v + 16)?)?;
        }
        i += 1;
    }
    o.e32_header(0x29, 16, mask, 0)?;
    // Header extras. Derived: +0x24/+0x26 = VBIOS header u16s at 4/6; +0x28 mask of
    // type-0x0a policies, split by entry byte 34 into +0x2c (0) / +0x30 (1); +0x34 mask
    // of type-0x04 policies. [O] AMBIGUOUS on one card: +0x0c (= hdr[0]), +0x0d/+0x0e
    // = 1, +0x10 (= hdr[0x1e]), the 0xff array +0x11..+0x23 with +0x12 = hdr[0x0a] and
    // +0x15 = hdr[9] (0x0f is also hdr[0x1f]), +0x4c / +0x88 = 0xff, +0x58 = 1.
    if hs < 0x1f {
        return None;
    }
    let (mut m0a, mut m0a0, mut m0a1, mut m04) = (0u32, 0u32, 0u32, 0u32);
    let mut i = 0;
    while i < n {
        let v = t + hs + i * es;
        match vb.b(v)? {
            0x0a => {
                m0a |= 1 << i;
                if vb.b(v + 34)? != 0 {
                    m0a1 |= 1 << i;
                } else {
                    m0a0 |= 1 << i;
                }
            }
            0x04 => m04 |= 1 << i,
            _ => {}
        }
        i += 1;
    }
    o.u8(0x0c, vb.b(t)?)?;
    o.u8(0x0d, 1)?;
    o.u8(0x0e, 1)?;
    o.u8(0x10, vb.b(t + 0x1e)?)?;
    let mut k = 0x11;
    while k < 0x24 {
        o.u8(k, 0xff)?;
        k += 1;
    }
    o.u8(0x12, vb.b(t + 0x0a)?)?;
    o.u8(0x15, vb.b(t + 9)?)?;
    o.copy(0x24, vb, t + 4, 4)?;
    o.u32(0x28, m0a)?;
    o.u32(0x2c, m0a0)?;
    o.u32(0x30, m0a1)?;
    o.u32(0x34, m04)?;
    o.u8(0x4c, 0xff)?;
    o.u8(0x58, 1)?;
    o.u8(0x88, 0xff)?;
    // Sub-group 1 after the 32 slots: BIT 'P' slot 0x4c (5-byte entries: type, u16
    // weight FXP8.8 -> FXP4.12). Sub-group 2: slot 0x44 (count only; empty here). [O]
    let sub = 0xa0 + 32 * 0x1e0;
    let rel = vb.table(0x4c)?;
    let (rhs, res, rn) = (
        usize::from(vb.b(rel + 1)?),
        usize::from(vb.b(rel + 2)?),
        usize::from(vb.b(rel + 3)?),
    );
    if res < 3 || rn > 32 {
        return None;
    }
    let mut i = 0;
    while i < rn {
        let r = rel + rhs + i * res;
        o.u32(sub + 0x10 + i * 0x30 + 4, u32::from(vb.b(r)?))?;
        o.u32(sub + 0x10 + i * 0x30 + 8, u32::from(vb.u16(r + 1)?) << 4)?;
        i += 1;
    }
    o.u32(sub, 0x01 | 0xff << 8 | 0xff << 16)?;
    o.u16(sub + 4, rn as u16)?;
    o.u32(sub + 8, if rn == 32 { u32::MAX } else { (1u32 << rn) - 1 })?;
    let sub2 = sub + 0x10 + 32 * 0x30;
    let empty = vb.table(0x44)?;
    o.u32(sub2, 0x01 | 0xff << 8 | 0xff << 16)?;
    o.u16(sub2 + 4, u16::from(vb.b(empty + 3)?)) // [O] count only
}

/// The PWR_DEVICE status region stock rewrites before each power copy-out: an E32 header
/// (class 0x28) and an empty sub-group header; the PMU fills the per-device records
/// (power mW at +0x1c, current mA +0x20, voltage uV +0x24 for device 0). [O]
pub const COPY_OUT: Group = Group {
    class: 0x28,
    surface: 0x3_8690,
    region: 0xe20,
};

/// Index of the copy-out in [`request_len`] / [`request_byte`] (0..=8 are the SETs).
pub const COPY_OUT_CMD: usize = 9;

/// Largest request [`request_len`] returns.
pub const REQUEST_MAX: usize = 0x434;

/// [O] Request length per command in stock's stream (`GROUPS` order, then the copy-out).
/// Eight are 0x14 + the group's entry stride (0x420, 0x110, 0x1e0, 0x10, 0x30, 0x3f0,
/// 0x150, 0x1e0) and the copy-out is 0x14 + the 0x60 status stride; VFE equations (0x1a,
/// stride 0x90) are the exception at 0x124, so the sizes are kept as recorded.
const REQUEST_LEN: [u16; 10] = [
    0x434, 0x124, 0x1f4, 0x124, 0x24, 0x44, 0x404, 0x164, 0x1f4, 0x74,
];

/// Length of request `cmd` (0..=8: the SET for `GROUPS[cmd]`; [`COPY_OUT_CMD`]: the
/// copy-out), or `None` past the end.
pub fn request_len(cmd: usize) -> Option<usize> {
    REQUEST_LEN.get(cmd).map(|&n| usize::from(n))
}

/// Byte `i` of request `cmd`. Stock's requests (all on the low-priority queue) are zero
/// except: [1] unit (0x13 PERF for classes 0x19..0x1c, 0x18 PMGR otherwise), [4] 0x1b
/// ([O] constant, meaning unknown), [0x10] class, [0x11] 1 for the copy-out (bCopyOut).
pub fn request_byte(cmd: usize, i: usize) -> u8 {
    let (class, copy_out) = match cmd {
        COPY_OUT_CMD => (COPY_OUT.class, true),
        c if c < GROUPS.len() => (GROUPS[c].class, false),
        _ => return 0,
    };
    match i {
        1 if (0x19..=0x1c).contains(&class) => 0x13,
        1 => 0x18,
        4 => 0x1b,
        0x10 => class,
        0x11 => u8::from(copy_out),
        _ => 0,
    }
}

/// PWR_DEVICE group slot count: the highest device index + 1. [O] 8 on the reference board
/// (mask 0x83); 16 for mask 0x83ff on a PCIe board in #136, where the hard-coded 8 made the
/// PMU fault in the device walk and the derived count let the group SET return status 0.
pub fn pwr_device_slots(mask: u32) -> u16 {
    (32 - mask.leading_zeros()) as u16
}

/// What the copy-out region needs from the VBIOS: the PWR_DEVICE mask (devices of type
/// 1 or 2) and the sub-group count (highest input index of a type-2 device + 1), the same
/// values the SET group (command 8) carries. `None` if the table is not understood.
pub fn pwr_device_status_shape(vb: &Vbios<'_>) -> Option<(u32, u16)> {
    let d = pwr_devices(vb)?;
    Some((d.mask, d.top))
}

/// Byte `i` of the copy-out region for a [`pwr_device_status_shape`]: header
/// `01 ff 28 00`, slots ([`pwr_device_slots`], as the SET group), mask; at 0xc10 (after 32 status
/// slots of 0x60) the sub-group header `01 ff ff 00`, count, mask 0; zero elsewhere.
pub fn copy_out_byte(mask: u32, count: u16, i: usize) -> u8 {
    const SUB: usize = 0x10 + 32 * 0x60;
    let m = mask.to_le_bytes();
    let c = count.to_le_bytes();
    match i {
        0 | SUB => 0x01,
        1 => 0xff,
        2 => COPY_OUT.class,
        4 => pwr_device_slots(mask) as u8,
        8..=11 => m[i - 8],
        _ if i == SUB + 1 || i == SUB + 2 => 0xff,
        _ if i == SUB + 4 || i == SUB + 5 => c[i - SUB - 4],
        _ => 0,
    }
}

#[cfg(test)]
#[path = "gv100_pmu_tables_tests.rs"]
mod tests;
