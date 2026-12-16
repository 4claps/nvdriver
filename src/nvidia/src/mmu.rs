//! Pure580.178.04 UVM page-format operations. No GPU mapping is activated.
//! DMA addresses are caller-supplied device-visible addresses, never CPU pointers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Architecture {
    Maxwell,
    Pascal,
    Volta,
    VoltaIntegrated,
    Turing,
    Ampere,
    Hopper,
    Blackwell,
    BlackwellIntegrated,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Capability {
    pub va_bits: u8,
    pub page_sizes: &'static [u64],
    pub format: u8,
}
pub const K4: u64 = 4096;
pub const K64: u64 = 65536;
pub const K128: u64 = 131072;
pub const M2: u64 = 2 * 1024 * 1024;
pub const M512: u64 = 512 * 1024 * 1024;
pub const G256: u64 = 256 * 1024 * 1024 * 1024;
impl Architecture {
    pub const fn capability(self) -> Capability {
        match self {
            Self::Maxwell => Capability {
                va_bits: 40,
                page_sizes: &[K4, K64, K128],
                format: 1,
            },
            Self::Pascal | Self::Volta | Self::VoltaIntegrated | Self::Turing => Capability {
                va_bits: 49,
                page_sizes: &[K4, K64, M2],
                format: 2,
            },
            Self::Ampere => Capability {
                va_bits: 49,
                page_sizes: &[K4, K64, M2, M512],
                format: 2,
            },
            Self::Hopper => Capability {
                va_bits: 57,
                page_sizes: &[K4, K64, M2, M512],
                format: 3,
            },
            Self::Blackwell => Capability {
                va_bits: 57,
                page_sizes: &[K4, K64, M2, M512, G256],
                format: 3,
            },
            Self::BlackwellIntegrated => Capability {
                va_bits: 57,
                page_sizes: &[K4, K64, M2],
                format: 3,
            },
        }
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Aperture {
    Video,
    SystemCoherent,
    SystemNonCoherent,
    Peer(u8),
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Protection {
    ReadOnly,
    ReadWrite,
    ReadWriteAtomic,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Pte {
    pub address: u64,
    pub aperture: Aperture,
    pub protection: Protection,
    pub cached: bool,
    pub access_counters_disabled: bool,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    Alignment,
    AddressWidth,
    UnsupportedPage,
    UnsupportedFlags,
    InvalidAperture,
    InvalidEntry,
    NotMapped,
    TableRead,
    Overflow,
    BufferTooSmall,
    Conflict,
    InvalidRange,
    RollbackFailed,
}
fn mask(bits: u8) -> u64 {
    (1u64 << bits) - 1
}
/// Shifts of the four interior levels of a 49-bit Volta tree, root first.
///
/// The leaf level is selected separately: shift 12 with a 9-bit index for
/// 4 KiB pages, or shift 16 with a 5-bit index for 64 KiB pages.
pub const LEVEL_SHIFTS: [u8; 4] = [47, 38, 29, 21];
/// Index widths, in bits, of the four interior levels, root first.
pub const LEVEL_WIDTHS: [u8; 4] = [2, 9, 9, 8];
/// Index selected by `va` at interior `level` (0 = root).
pub const fn level_index(va: u64, level: usize) -> u64 {
    (va >> LEVEL_SHIFTS[level]) & ((1u64 << LEVEL_WIDTHS[level]) - 1)
}
/// Byte offset of the PDE that selects the next level down.
///
/// Level 3 stores dual 8-byte entries: the even half continues to a 64 KiB or
/// 2 MiB mapping, and the odd half selects the 4 KiB leaf table.
pub const fn level_entry_offset(va: u64, level: usize) -> u64 {
    level_index(va, level) * if level == 3 { 16 } else { 8 } + if level == 3 { 8 } else { 0 }
}
/// Byte offset of the 4 KiB PTE inside the leaf table.
pub const fn leaf_entry_offset(va: u64) -> u64 {
    ((va >> 12) & 0x1ff) * 8
}
fn address_bits(arch: Architecture, ap: Aperture) -> u8 {
    match (arch, ap) {
        (Architecture::Maxwell, Aperture::SystemCoherent) => 40,
        (Architecture::Maxwell, _) => 37,
        (Architecture::Pascal, Aperture::Video | Aperture::Peer(_)) => 37,
        (
            Architecture::Volta | Architecture::Turing | Architecture::Ampere,
            Aperture::Video | Aperture::Peer(_),
        ) => 47,
        (Architecture::VoltaIntegrated, _) => 40,
        (
            Architecture::Hopper | Architecture::Blackwell | Architecture::BlackwellIntegrated,
            Aperture::Video,
        ) => 40,
        (Architecture::Hopper | Architecture::Blackwell | Architecture::BlackwellIntegrated, _) => {
            52
        }
        _ => 58,
    }
}
pub fn encode_pte(arch: Architecture, p: Pte, page: u64) -> Result<u64, Error> {
    if !arch.capability().page_sizes.contains(&page) {
        return Err(Error::UnsupportedPage);
    }
    if p.address & (page - 1) != 0 {
        return Err(Error::Alignment);
    }
    if p.address > mask(address_bits(arch, p.aperture)) {
        return Err(Error::AddressWidth);
    }
    if matches!(p.aperture,Aperture::Peer(n) if n>7)
        || (arch == Architecture::VoltaIntegrated
            && !matches!(
                p.aperture,
                Aperture::SystemCoherent | Aperture::SystemNonCoherent
            ))
    {
        return Err(Error::InvalidAperture);
    }
    if arch.capability().format != 3
        && (p.access_counters_disabled
            || (p.aperture == Aperture::SystemNonCoherent && arch != Architecture::VoltaIntegrated))
    {
        return Err(Error::UnsupportedFlags);
    }
    let ap = match p.aperture {
        Aperture::Video => 0,
        Aperture::Peer(_) => 1,
        Aperture::SystemCoherent => 2,
        Aperture::SystemNonCoherent => 3,
    };
    let a = p.address >> 12;
    let peer = match p.aperture {
        Aperture::Peer(n) => n as u64,
        _ => 0,
    };
    let ro = p.protection == Protection::ReadOnly;
    let bits = match arch.capability().format {
        1 => {
            1 | ((ro as u64) << 2)
                | ((a & mask(if ap == 2 { 28 } else { 25 })) << 4)
                | (peer << 29)
                | ((!p.cached as u64) << 32)
                | (ap << 33)
                | ((ro as u64) << 63)
        }
        2 => {
            let address = if ap >= 2 {
                a << 8
            } else {
                ((a & mask(25)) << 8) | ((a >> 25) << 36) | (peer << 33)
            };
            let kind = if matches!(arch, Architecture::Turing | Architecture::Ampere) {
                6u64 << 56
            } else {
                0
            };
            1 | (ap << 1)
                | ((!p.cached as u64) << 3)
                | ((ro as u64) << 6)
                | (((p.protection != Protection::ReadWriteAtomic) as u64) << 7)
                | address
                | kind
        }
        _ => {
            let pcf = match p.protection {
                Protection::ReadOnly => 12,
                Protection::ReadWrite => 8,
                Protection::ReadWriteAtomic => 0,
            } | (!p.cached as u64)
                | ((p.access_counters_disabled as u64) << 4);
            1 | (ap << 1) | (pcf << 3) | (6 << 8) | p.address | (peer << 61)
        }
    };
    Ok(bits)
}
/// Decoder accepts only the ordinary uncompressed PTE subset this module encodes;
/// encrypted/privileged/sparse/reflected/reserved combinations are rejected.
pub fn decode_pte(arch: Architecture, bits: u64, page: u64) -> Result<Pte, Error> {
    if bits & 1 == 0 {
        return Err(Error::NotMapped);
    }
    let f = arch.capability().format;
    let ap = if f == 1 {
        (bits >> 33) & 3
    } else {
        (bits >> 1) & 3
    };
    let peer = if f == 1 {
        (bits >> 29) & 7
    } else if f == 2 {
        (bits >> 33) & 7
    } else {
        (bits >> 61) & 7
    };
    let aperture = match ap {
        0 => Aperture::Video,
        1 => Aperture::Peer(peer as u8),
        2 => Aperture::SystemCoherent,
        _ => Aperture::SystemNonCoherent,
    };
    let address = if f == 1 {
        ((bits >> 4) & mask(if ap == 2 { 28 } else { 25 })) << 12
    } else if f == 2 {
        if ap >= 2 {
            ((bits >> 8) & mask(46)) << 12
        } else {
            (((bits >> 8) & mask(25)) | (((bits >> 36) & mask(18)) << 25)) << 12
        }
    } else {
        bits & if ap == 0 {
            0xff_ffff_f000
        } else {
            0x000f_ffff_ffff_f000
        }
    };
    let (protection, cached, access_counters_disabled) = if f == 1 {
        (
            if bits & 4 != 0 {
                Protection::ReadOnly
            } else {
                Protection::ReadWriteAtomic
            },
            bits & (1 << 32) == 0,
            false,
        )
    } else if f == 2 {
        (
            if bits & 64 != 0 {
                Protection::ReadOnly
            } else if bits & 128 != 0 {
                Protection::ReadWrite
            } else {
                Protection::ReadWriteAtomic
            },
            bits & 8 == 0,
            false,
        )
    } else {
        let pcf = (bits >> 3) & 31;
        let prot = match pcf & 14 {
            12 => Protection::ReadOnly,
            8 => Protection::ReadWrite,
            0 => Protection::ReadWriteAtomic,
            _ => return Err(Error::InvalidEntry),
        };
        (prot, pcf & 1 == 0, pcf & 16 != 0)
    };
    let p = Pte {
        address,
        aperture,
        protection,
        cached,
        access_counters_disabled,
    };
    if encode_pte(arch, p, page)? != bits {
        return Err(Error::InvalidEntry);
    }
    Ok(p)
}
/// Volta PDE with NO_ATS only at PDE1/UVM depth2. No peer tables are accepted.
pub fn encode_volta_pde(address: u64, ap: Aperture, depth: u8, ats: bool) -> Result<u64, Error> {
    if depth > 2 {
        return Err(Error::InvalidRange);
    }
    let a = table_address(address, ap, 12)?;
    Ok(a | if ats && depth == 2 { 32 } else { 0 })
}
fn table_address(address: u64, ap: Aperture, shift: u8) -> Result<u64, Error> {
    if address & mask(shift) != 0 {
        return Err(Error::Alignment);
    }
    let (bits, apbits) = match ap {
        Aperture::Video => (37, 1),
        Aperture::SystemCoherent => (58, 2),
        _ => return Err(Error::InvalidAperture),
    };
    if address > mask(bits) {
        return Err(Error::AddressWidth);
    }
    Ok(((address >> shift) << if shift == 8 { 4 } else { 8 }) | (apbits << 1) | 8)
}
pub fn encode_volta_dual(
    big: Option<(u64, Aperture)>,
    small: Option<(u64, Aperture)>,
) -> Result<[u64; 2], Error> {
    Ok([
        match big {
            Some((a, p)) => table_address(a, p, 8)?,
            None => 0,
        },
        match small {
            Some((a, p)) => table_address(a, p, 12)?,
            None => 0,
        },
    ])
}
pub trait PageTableReader {
    fn read_entry(&self, table_dma: u64, index: usize) -> Result<u64, Error>;
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Translation {
    pub address: u64,
    pub page_size: u64,
    pub pte: Pte,
}
/// Explicit4K/64K/2M Volta walk. A4K request does not probe a potentially
/// shadowing64K entry: the caller must supply the installed page-size layout.
pub fn walk_volta<R: PageTableReader>(
    reader: &R,
    root: u64,
    va: u64,
    page: u64,
) -> Result<Translation, Error> {
    if ![K4, K64, M2].contains(&page) {
        return Err(Error::UnsupportedPage);
    }
    let high = va >> 49;
    if high != 0 && (high != mask(15) || va & (1 << 48) == 0) {
        return Err(Error::AddressWidth);
    }
    if root & (K4 - 1) != 0 {
        return Err(Error::Alignment);
    }
    let va = va & mask(49);
    let mut table = root;
    for depth in 0..5 {
        let index = if depth == 4 {
            ((va >> if page == K64 { 16 } else { 12 }) & mask(if page == K64 { 5 } else { 9 }))
                as usize
        } else {
            level_index(va, depth) as usize
        };
        let mut raw = reader.read_entry(table, if depth == 3 { index * 2 } else { index })?;
        if depth == 4 || (depth == 3 && raw & 1 != 0) {
            let actual = if depth == 3 { M2 } else { page };
            if actual != page {
                return Err(Error::Conflict);
            }
            let p = decode_pte(Architecture::Volta, raw, actual)?;
            return Ok(Translation {
                address: p.address + (va & (actual - 1)),
                page_size: actual,
                pte: p,
            });
        }
        if depth == 3 && page == K4 {
            raw = reader.read_entry(table, index * 2 + 1)?
        }
        if raw & 1 != 0 {
            return Err(Error::InvalidEntry);
        }
        let ap = (raw >> 1) & 3;
        if ap == 0 {
            return Err(Error::NotMapped);
        }
        if ap != 1 && ap != 2 {
            return Err(Error::InvalidAperture);
        }
        let shift = if depth == 3 && page == K64 { 8 } else { 12 };
        let lo = if shift == 8 { 4 } else { 8 };
        table = ((raw >> lo)
            & mask(if ap == 1 {
                if shift == 8 {
                    29
                } else {
                    25
                }
            } else {
                if shift == 8 {
                    50
                } else {
                    46
                }
            }))
            << shift;
        let expected = if depth == 3 {
            table_address(
                table,
                if ap == 1 {
                    Aperture::Video
                } else {
                    Aperture::SystemCoherent
                },
                shift,
            )?
        } else {
            encode_volta_pde(
                table,
                if ap == 1 {
                    Aperture::Video
                } else {
                    Aperture::SystemCoherent
                },
                depth as u8,
                raw & 32 != 0,
            )?
        };
        if expected != raw {
            return Err(Error::InvalidEntry);
        }
    }
    Err(Error::NotMapped)
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PageWrite {
    pub va: u64,
    pub old: u64,
    pub new: u64,
}
/// Invalid big entries intentionally suppress fallback to4K mappings, matching
/// the actual UVM unmapped_pte callbacks. Zero is not interchangeable with them.
pub fn unmapped_pte(arch: Architecture, page: u64) -> Result<u64, Error> {
    if !arch.capability().page_sizes.contains(&page) {
        return Err(Error::UnsupportedPage);
    }
    Ok(if arch == Architecture::Maxwell {
        if page == K4 {
            0
        } else {
            2
        }
    } else if page == K64 {
        if arch.capability().format == 3 {
            3 << 3
        } else {
            32
        }
    } else {
        0
    })
}
/// Software-only fixed slice map/unmap with all validation before mutation.
/// Entries represent one known leaf table and cannot allocate missing tables.
pub fn plan_leaf_update(
    arch: Architecture,
    entries: &[u64],
    start_va: u64,
    start_index: usize,
    page: u64,
    mapping: Option<Pte>,
    journal: &mut [PageWrite],
) -> Result<(), Error> {
    if !arch.capability().page_sizes.contains(&page) {
        return Err(Error::UnsupportedPage);
    }
    if journal.is_empty() {
        return Err(Error::InvalidRange);
    }
    if start_va & (page - 1) != 0 {
        return Err(Error::Alignment);
    }
    let last_va = start_va
        .checked_add(
            page.checked_mul(journal.len() as u64)
                .ok_or(Error::Overflow)?
                - 1,
        )
        .ok_or(Error::Overflow)?;
    let bits = arch.capability().va_bits;
    let valid_va =
        |v: u64| v >> bits == 0 || (v >> bits == mask(64 - bits) && v & (1u64 << (bits - 1)) != 0);
    if !valid_va(start_va) || !valid_va(last_va) {
        return Err(Error::AddressWidth);
    }
    let end = start_index
        .checked_add(journal.len())
        .ok_or(Error::Overflow)?;
    if end > entries.len() {
        return Err(Error::BufferTooSmall);
    }
    let count = journal.len() as u64;
    start_va
        .checked_add(page.checked_mul(count).ok_or(Error::Overflow)?)
        .ok_or(Error::Overflow)?;
    for (i, slot) in journal.iter_mut().enumerate() {
        let old = entries[start_index + i];
        let new = match mapping {
            Some(mut p) => {
                if old != 0 && old != unmapped_pte(arch, page)? {
                    return Err(Error::Conflict);
                }
                p.address = p
                    .address
                    .checked_add((i as u64).checked_mul(page).ok_or(Error::Overflow)?)
                    .ok_or(Error::Overflow)?;
                encode_pte(arch, p, page)?
            }
            None => unmapped_pte(arch, page)?,
        };
        *slot = PageWrite {
            va: start_va + i as u64 * page,
            old,
            new,
        };
    }
    Ok(())
}
pub trait LeafWriter {
    fn replace(&mut self, va: u64, expected: u64, new: u64) -> Result<(), Error>;
}
/// Rolls back completed writes in reverse order; errors must mean no write took
/// place. A rollback failure is surfaced and is never reported as atomic success.
pub fn apply_plan<W: LeafWriter>(writer: &mut W, plan: &[PageWrite]) -> Result<(), Error> {
    for (i, p) in plan.iter().enumerate() {
        if let Err(e) = writer.replace(p.va, p.old, p.new) {
            for done in plan[..i].iter().rev() {
                if writer.replace(done.va, done.new, done.old).is_err() {
                    return Err(Error::RollbackFailed);
                }
            }
            return Err(e);
        }
    }
    Ok(())
}
/// Publication/TLB operations deliberately remain separate from CPU encoding.
/// Implementations require a real initialized address space, GPU semaphore and
/// completion ordering; this module has no implementation that touches hardware.
pub trait TranslationPublisher {
    fn publish_and_invalidate(&mut self, start: u64, length: u64, page: u64) -> Result<(), Error>;
}
#[cfg(test)]
#[path = "mmu/tests.rs"]
mod tests;

#[path = "mmu/gv100.rs"]
pub mod gv100;
#[path = "mmu/page_table.rs"]
pub mod page_table;
#[path = "mmu/table_store.rs"]
pub mod table_store;
#[path = "mmu/transaction.rs"]
pub mod transaction;

#[path = "mmu/root_migration.rs"]
pub mod root_migration;

#[path = "mmu/ramin.rs"]
pub mod ramin;

#[path = "mmu/instance.rs"]
pub mod instance;

#[path = "mmu/gv100_channel.rs"]
pub mod gv100_channel;

#[path = "mmu/engine_discovery.rs"]
pub mod engine_discovery;

#[path = "mmu/engine_cache.rs"]
pub mod engine_cache;

#[path = "mmu/fault_ring.rs"]
pub mod fault_ring;

#[path = "mmu/fault_decode.rs"]
pub mod fault_decode;

#[path = "mmu/fault_channels.rs"]
pub mod fault_channels;

#[path = "mmu/gr_fault.rs"]
pub mod gr_fault;

#[path = "mmu/mmu_recovery.rs"]
pub mod mmu_recovery;

#[path = "mmu/group_recovery.rs"]
pub mod group_recovery;

pub mod fault_setup;

pub mod bar2;

pub mod bar1_dynamic;
pub mod bar1_setup;
pub mod bar2_setup;
pub mod gp106;
pub mod gp106_bar2_tables;
pub mod gp106_bootstrap;
pub mod gp106_sec2;
pub mod gp106_sec2_remove;
pub mod placement;

pub mod rm_tlb;

pub mod init;

pub mod system_os;

pub mod nbsi_prefix;

pub mod arena_tables;
pub mod pramin;
pub mod v2_map;
pub mod vram;
