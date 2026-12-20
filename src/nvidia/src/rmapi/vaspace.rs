//! GPU virtual address spaces as the RM API presents them (slice 4): CPU-side state only.
//!
//! Classes and commands, each executed in the original (580.178.04, GV100) by
//! `tools/check_rmapi_binary.py` (cases `gpu-vaspace`, `gpu-vaspace-dependants`) on the GPU
//! object its own attach built, after the missing-engine sweep and KernelMemorySystem
//! StatePreInitLocked `_nv041691rm` (the constructor reads the memory-system static
//! configuration that body builds; without it the original dereferences a null pointer):
//!
//! | object | original | here |
//! |---|---|---|
//! | 0x90f1 `FERMI_VASPACE_A` | VaSpaceApi constructor `_nv059869rm` -> `_nv060601rm` (vmmCreateVaspace) -> `_nv059856rm` -> `_nv034563rm` (gvaspaceConstruct_) | [`construct`] |
//! | 0x801806 `NV0080_CTRL_CMD_DMA_ADV_SCHED_GET_VA_CAPS` | `_nv022155rm` -> `_nv034588rm` | [`va_caps`] |
//! | 0x503c `NV50_THIRD_PARTY_P2P` | `_nv059452rm` | [`p2p_type`] |
//! | 0x503c0102 / 0x503c0103 | `_nv059454rm` / `_nv059457rm` | [`P2p::register`], [`P2p::unregister`] |
//!
//! The rules follow the matching public source (`vaspace_api.c`, `gpu_vaspace.c`,
//! `third_party_p2p.c`), whose structure the closed constructor has; every status and
//! reply byte below was compared with the executed original. The constructor and the
//! controls read and write no register (asserted by the oracle), so nothing here needs a
//! bring-up level. What the original does later for such a space on hardware (page
//! directory commit, PTE writes, TLB invalidation) is behind [`PageDirectory`], which has
//! no implementation yet.
//!
//! Constants of a GV100: the GMMU format is version 2 with a 49-bit address space
//! (`mmu/gv100.rs`), the big page table covers 2 MiB, the compression page size is 64 KiB
//! (`1 << 0x10`, MemorySystem HAL +0xed8 `_nv044826rm`, read at instruction level together
//! with its consumer `_nv041632rm`).
//!
//! Not established, and answered NOT_SUPPORTED instead of guessed: a size together with
//! the flags SHARED_MANAGEMENT (0x4, the limit is rounded to the root page size) or
//! VA_INTERNAL_LIMIT (0x80, a limit below the internal range is refused); the default
//! address space of a device made with VA flags or a VA size.
use crate::rmapi::status;
use nv_rs_abi::NvStatus;

pub const CLASS_VASPACE: u32 = 0x90f1;
pub const CLASS_THIRD_PARTY_P2P: u32 = 0x503c;
pub const CMD_VA_CAPS: u32 = 0x80_1806;
pub const CMD_P2P_REGISTER_VA_SPACE: u32 = 0x503c_0102;
pub const CMD_P2P_UNREGISTER_VA_SPACE: u32 = 0x503c_0103;

/// `NV_VASPACE_ALLOCATION_PARAMETERS`: index +0, flags +4, vaSize +8, vaStartInternal +16,
/// vaLimitInternal +24, bigPageSize +32, vaBase +40, pasid +48.
pub const PARAMS_BYTES: usize = 56;
/// `NV0080_CTRL_DMA_ADV_SCHED_GET_VA_CAPS_PARAMS`.
pub const VA_CAPS_BYTES: usize = 192;

pub const FLAG_SHARED_MANAGEMENT: u32 = 0x4;
pub const FLAG_EXTERNALLY_OWNED: u32 = 0x8;
pub const FLAG_NVLINK_ATS: u32 = 0x10;
pub const FLAG_MIRRORED: u32 = 0x20;
pub const FLAG_PAGE_FAULTING: u32 = 0x40;
pub const FLAG_VA_INTERNAL_LIMIT: u32 = 0x80;
pub const FLAG_ALLOW_ZERO_ADDRESS: u32 = 0x100;
pub const FLAG_NVLINK_ATS_TEST: u32 = 0x4000;

/// Last address of the 49-bit space of the version 2 format.
pub const VA_LIMIT_MAX: u64 = (1 << 49) - 1;
/// Last address of the 40-bit space of Maxwell MMU v1 (GM10x). The stock 580
/// GM107 mmiotrace shows CUDA channels with `+0x208 = 0xff_ffffffff`
/// (hwtest 16 follow-up: the instance-block limit word comes from here).
pub const VA_LIMIT_MAX_40: u64 = (1 << 40) - 1;
/// `gvaspaceGetReservedVaspaceBase`: where a space starts when the caller names no base.
pub const VA_START_MIN: u64 = 0x10_0000;
pub const SMALL_PAGE: u64 = 0x1000;
pub const BIG_PAGE_64K: u32 = 0x1_0000;
pub const BIG_PAGE_128K: u32 = 0x2_0000;
/// Coverage of one big or small page table (a version 2 PDE0 entry).
pub const PAGE_TABLE_COVERAGE: u32 = 0x20_0000;
pub const COMPRESSION_PAGE: u32 = 0x1_0000;

/// `NV_DEVICE_ALLOCATION_VAMODE_*` of the device a space belongs to.
pub const VAMODE_OPTIONAL: u32 = 0;
pub const VAMODE_SINGLE: u32 = 1;

fn word(params: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes(params[offset..offset + 4].try_into().unwrap())
}
fn quad(params: &[u8], offset: usize) -> u64 {
    u64::from_le_bytes(params[offset..offset + 8].try_into().unwrap())
}
fn put(params: &mut [u8], offset: usize, value: u32) {
    params[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
}
fn put_quad(params: &mut [u8], offset: usize, value: u64) {
    params[offset..offset + 8].copy_from_slice(&value.to_le_bytes());
}

/// One address space (OBJGVASPACE): the range the client may use and how it is managed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VaSpace {
    /// OBJVASPACE `vasStart`.
    pub start: u64,
    /// OBJVASPACE `vasLimit`.
    pub limit: u64,
    /// Big page size of the format the space uses: 64 KiB or 128 KiB.
    pub big_page: u32,
    /// The client (UVM) owns the page tables: RM builds none and only records the page
    /// directory the owner commits.
    pub externally_owned: bool,
    /// Channels of the space run with replayable faults enabled.
    pub fault_capable: bool,
    /// Maxwell GM10x (MMU v1): the space is 40-bit and the instance-block PDB
    /// words carry no VER2/64K or fault-replay bits (stock 580 GM107 mmiotrace:
    /// `+0x200 = 0x00210000`, `+0x208 = 0xff_ffffffff`).
    pub maxwell: bool,
}

impl VaSpace {
    /// The space a device of VA mode 0 or 1 is constructed with (no flags, no size).
    pub const DEVICE_DEFAULT: Self = Self {
        start: VA_START_MIN,
        limit: VA_LIMIT_MAX,
        big_page: BIG_PAGE_64K,
        externally_owned: false,
        fault_capable: false,
        maxwell: false,
    };
    /// [`DEVICE_DEFAULT`] of a device on a chip whose MMU is version 1 with a
    /// 40-bit address space (GM10x).
    pub const fn device_default(maxwell: bool) -> Self {
        Self {
            start: VA_START_MIN,
            limit: if maxwell {
                VA_LIMIT_MAX_40
            } else {
                VA_LIMIT_MAX
            },
            big_page: BIG_PAGE_64K,
            externally_owned: false,
            fault_capable: false,
            maxwell,
        }
    }
    pub const fn size(&self) -> u64 {
        self.limit.saturating_sub(self.start).saturating_add(1)
    }
}

/// What a successful 0x90f1 allocation is bound to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Constructed {
    /// A new space (index 0, `NV_VASPACE_ALLOCATION_INDEX_GPU_NEW`).
    New(VaSpace),
    /// A reference to the default space of the device (index 3).
    DeviceDefault,
}

/// `translateAllocFlagsToVASpaceFlags` for a caller without kernel privilege.
fn flags_refused(flags: u32) -> bool {
    flags & (FLAG_NVLINK_ATS | FLAG_NVLINK_ATS_TEST) != 0
        || (flags & FLAG_PAGE_FAULTING != 0 && flags & FLAG_EXTERNALLY_OWNED == 0)
        || (flags & FLAG_MIRRORED != 0 && flags & FLAG_EXTERNALLY_OWNED != 0)
}

/// The VaSpaceApi constructor for a caller without kernel privilege. `device_mode` is the
/// VA mode of the device above the object and `device_default` its default space. `maxwell`
/// marks a GM10x device (MMU v1): a zero limit becomes the 40-bit maximum and a
/// larger requested limit is refused. On success `vaBase` and `vaSize` of the block are
/// rewritten; nothing else is.
pub fn construct(
    params: &mut [u8],
    device_mode: u32,
    device_default: Option<&VaSpace>,
    maxwell: bool,
) -> Result<Constructed, NvStatus> {
    if params.len() < PARAMS_BYTES {
        return Err(status::INVALID_ARGUMENT);
    }
    let (index, flags) = (word(params, 0), word(params, 4));
    let (size, base, big) = (quad(params, 8), quad(params, 40), word(params, 32));
    if flags_refused(flags) {
        return Err(status::INVALID_ARGUMENT);
    }
    // Index 1 names the BAR1 space, which only a kernel caller may reference.
    if index == 1 {
        return Err(status::INVALID_ARGUMENT);
    }
    if device_mode == VAMODE_SINGLE {
        return Err(status::INVALID_STATE);
    }
    let (space, bound) = match index {
        0 => {
            if big != 0 && big != BIG_PAGE_64K && big != BIG_PAGE_128K {
                return Err(status::INVALID_ARGUMENT);
            }
            let mut limit = 0;
            if size != 0 {
                limit = base.wrapping_add(size).wrapping_sub(1);
                if limit < base {
                    return Err(status::INVALID_ARGUMENT);
                }
                if flags & (FLAG_SHARED_MANAGEMENT | FLAG_VA_INTERNAL_LIMIT) != 0 {
                    // Not established (see the module text).
                    return Err(status::NOT_SUPPORTED);
                }
            }
            // gvaspaceConstruct_: a mirrored space needs the version 1 format.
            if flags & FLAG_MIRRORED != 0 {
                return Err(status::ILLEGAL_ACTION);
            }
            // A limit of 0 asks for the whole space (40-bit on a GM10x MMU v1).
            let whole = if maxwell {
                VA_LIMIT_MAX_40
            } else {
                VA_LIMIT_MAX
            };
            if limit == 0 {
                limit = whole;
            } else if limit > whole {
                return Err(status::INVALID_ARGUMENT);
            }
            let start = if base == 0 && flags & FLAG_ALLOW_ZERO_ADDRESS == 0 {
                VA_START_MIN
            } else {
                base
            };
            if start > limit {
                return Err(status::INVALID_ARGUMENT);
            }
            let space = VaSpace {
                start,
                limit,
                big_page: if big == 0 { BIG_PAGE_64K } else { big },
                externally_owned: flags & FLAG_EXTERNALLY_OWNED != 0,
                fault_capable: flags & FLAG_PAGE_FAULTING != 0,
                maxwell,
            };
            (space, Constructed::New(space))
        }
        // The device's own space; a device of VA mode 2 has none.
        3 => match device_default {
            Some(space) => (*space, Constructed::DeviceDefault),
            None => return Err(status::INVALID_STATE),
        },
        // The FLA space: kbusGetFlaVaspace is not supported on this chip.
        4 => return Err(status::NOT_SUPPORTED),
        // The global space (2) does not exist; larger indexes name nothing.
        _ => return Err(status::INVALID_STATE),
    };
    put_quad(params, 40, space.start);
    put_quad(params, 8, space.size());
    Ok(bound)
}

/// 0x801806: capabilities of one address space. `space_id` is the index the space was
/// allocated with (0 for every space this module makes). Bytes 44..164 (the fifteen
/// unused small-page formats), the handle and four padding bytes are not written.
pub fn va_caps(space: &VaSpace, params: &mut [u8]) -> NvStatus {
    if params.len() < VA_CAPS_BYTES {
        return status::INVALID_ARGUMENT;
    }
    let entry_bytes = 8;
    // vaBitCount, pdeCoverageBitCount, num4KPageTableFormats.
    put(params, 0, 49);
    put(params, 4, 21);
    put(params, 8, 1);
    put(params, 12, space.big_page);
    put(params, 16, COMPRESSION_PAGE);
    // dualPageTableSupported, idealVRAMPageSize.
    put(params, 20, 1);
    put(params, 24, space.big_page);
    // pageTableBigFormat and pageTable4KFormat[0]: table size in bytes, coverage.
    put(
        params,
        28,
        PAGE_TABLE_COVERAGE / space.big_page * entry_bytes,
    );
    put(params, 32, PAGE_TABLE_COVERAGE);
    put(
        params,
        36,
        PAGE_TABLE_COVERAGE / SMALL_PAGE as u32 * entry_bytes,
    );
    put(params, 40, PAGE_TABLE_COVERAGE);
    put_quad(params, 168, space.start);
    put(params, 176, 0);
    put_quad(
        params,
        184,
        SMALL_PAGE | u64::from(space.big_page) | u64::from(PAGE_TABLE_COVERAGE),
    );
    status::OK
}

/// The type field (bits 1:0) of `NV503C_ALLOC_PARAMETERS.flags`; no block means flags 0.
/// Only the BAR1 type exists on a GPU without coherent CPU mappings.
pub fn p2p_type(params: &[u8]) -> NvStatus {
    let flags = if params.len() >= 4 {
        word(params, 0)
    } else {
        0
    };
    match flags & 3 {
        1 => status::OK,
        // NVLINK: needs PDB_PROP_GPU_COHERENT_CPU_MAPPING.
        2 => status::INVALID_STATE,
        3 => status::INVALID_ARGUMENT,
        // PROPRIETARY.
        _ => status::NOT_SUPPORTED,
    }
}

pub const P2P_REGISTRATIONS: usize = 12;
const TOKEN_FIRST: u32 = 0xfe00;
const TOKEN_END: u32 = 0xff00;

/// The VA spaces registered with one ThirdPartyP2P object (`vaSpaceInfoMap`, keyed by the
/// VA space handle) and the resources the object has become a dependant of.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct P2p {
    registered: [Option<u32>; P2P_REGISTRATIONS],
    /// Handles that named a resource of the client when they were registered
    /// (`refAddDependant`). Unregistering does not remove the dependency.
    depends: [Option<u32>; P2P_REGISTRATIONS],
}

impl Default for P2p {
    fn default() -> Self {
        Self::new()
    }
}

impl P2p {
    pub const fn new() -> Self {
        Self {
            registered: [None; P2P_REGISTRATIONS],
            depends: [None; P2P_REGISTRATIONS],
        }
    }
    fn is_registered(&self, handle: u32) -> bool {
        self.registered.contains(&Some(handle))
    }
    pub fn depends_on(&self, handle: u32) -> bool {
        self.depends.contains(&Some(handle))
    }
    /// 0x503c0102 `NV503C_CTRL_CMD_REGISTER_VA_SPACE` (16 bytes: handle, token at +8). The
    /// handle is not validated. The token is the first value of 0xfe00..0xff00 that is not
    /// itself a registered *handle* (the original searches its handle-keyed map with the
    /// token), so every registration normally gets 0xfe00. `exists` says whether the handle
    /// names a resource of the client. Deviation: the fixed table answers NO_MEMORY when
    /// full, where the original allocates.
    pub fn register(&mut self, params: &mut [u8], exists: bool) -> NvStatus {
        if params.len() < 16 {
            return status::INVALID_ARGUMENT;
        }
        let handle = word(params, 0);
        let Some(token) = (TOKEN_FIRST..TOKEN_END).find(|token| !self.is_registered(*token)) else {
            return status::INSUFFICIENT_RESOURCES;
        };
        if self.is_registered(handle) {
            return status::INSERT_DUPLICATE_NAME;
        }
        let free = self.registered.iter().position(Option::is_none);
        let needs_dependency = handle != 0 && exists && !self.depends_on(handle);
        let dependency = self.depends.iter().position(Option::is_none);
        let (Some(slot), true) = (free, !needs_dependency || dependency.is_some()) else {
            return status::NO_MEMORY;
        };
        self.registered[slot] = Some(handle);
        if needs_dependency {
            self.depends[dependency.unwrap_or(0)] = Some(handle);
        }
        put_quad(params, 8, u64::from(token));
        status::OK
    }
    /// 0x503c0103 `NV503C_CTRL_CMD_UNREGISTER_VA_SPACE` (4 bytes).
    pub fn unregister(&mut self, params: &[u8]) -> NvStatus {
        if params.len() < 4 {
            return status::INVALID_ARGUMENT;
        }
        let handle = word(params, 0);
        match self
            .registered
            .iter_mut()
            .find(|entry| **entry == Some(handle))
        {
            Some(entry) => {
                *entry = None;
                status::OK
            }
            None => status::OBJECT_NOT_FOUND,
        }
    }
}

/// What a physical address space needs once the GPU has to see it. No implementation
/// exists: the trait records where this slice stops and what kernel wiring will need.
///
/// In the original these are `gvaspaceExternalRootDirCommit` `_nv034568rm` (reached from
/// 0x801813 `NV0080_CTRL_CMD_DMA_SET_PAGE_DIRECTORY`, a privileged command, and from
/// `rm_gpu_ops_set_page_directory` `_nv046861rm`, which is how UVM installs the directory
/// of the workload's externally owned space) and `gvaspaceExternalRootDirRevoke`
/// `_nv034570rm` (0x801814, `rm_gpu_ops_unset_page_directory`).
pub trait PageDirectory {
    /// Record the owner's page directory (framebuffer or system memory address, entry
    /// count) and rewrite the page-directory words of every channel instance block bound
    /// to the space. Needs: instance-block access (BAR2 or PRAMIN, bring-up level 4), and
    /// for bound channels a FIFO that can be preempted (level 6).
    fn commit(&mut self, space: &VaSpace, address: u64, entries: u32, sysmem: bool) -> NvStatus;
    /// Point the bound instance blocks back at RM's own (empty) root and forget the
    /// owner's directory.
    fn revoke(&mut self, space: &VaSpace) -> NvStatus;
}

#[cfg(test)]
mod tests {
    use super::*;
    fn block(index: u32, flags: u32, size: u64, base: u64) -> [u8; PARAMS_BYTES] {
        let mut params = [0u8; PARAMS_BYTES];
        put(&mut params, 0, index);
        put(&mut params, 4, flags);
        put_quad(&mut params, 8, size);
        put_quad(&mut params, 40, base);
        params
    }
    #[test]
    fn workload_address_spaces() {
        // The channel space: externally owned with page faulting, base 0x1000.
        let mut params = block(0, 0x48, 0, 0x1000);
        let Ok(Constructed::New(space)) = construct(&mut params, 2, None, false) else {
            panic!("refused");
        };
        assert!(space.externally_owned && space.fault_capable);
        assert_eq!(quad(&params, 8), 0x1_ffff_ffff_f000);
        // The RM-managed space at 0x5000000.
        let mut params = block(0, 0, 0, 0x500_0000);
        assert!(construct(&mut params, 2, None, false).is_ok());
        assert_eq!(quad(&params, 8), 0x1_ffff_fb00_0000);
        let mut caps = [0xa5u8; VA_CAPS_BYTES];
        assert_eq!(va_caps(&space, &mut caps), status::OK);
        assert_eq!(
            (word(&caps, 0), word(&caps, 12), word(&caps, 28)),
            (49, 0x1_0000, 0x100)
        );
        assert_eq!((quad(&caps, 168), quad(&caps, 184)), (0x1000, 0x21_1000));
        assert_eq!(caps[44], 0xa5);
    }
    #[test]
    fn tokens_follow_the_handle_keyed_search() {
        let mut p2p = P2p::new();
        let request = |handle: u32, exists: bool, p2p: &mut P2p| {
            let mut params = [0xa5u8; 16];
            put(&mut params, 0, handle);
            (p2p.register(&mut params, exists), quad(&params, 8))
        };
        assert_eq!(request(0x10, true, &mut p2p), (status::OK, 0xfe00));
        assert_eq!(
            request(0x10, true, &mut p2p).0,
            status::INSERT_DUPLICATE_NAME
        );
        assert_eq!(request(0xfe00, false, &mut p2p), (status::OK, 0xfe00));
        assert_eq!(request(0x11, false, &mut p2p), (status::OK, 0xfe01));
        assert!(p2p.depends_on(0x10) && !p2p.depends_on(0x11));
        assert_eq!(p2p.unregister(&0x10u32.to_le_bytes()), status::OK);
        assert_eq!(
            p2p.unregister(&0x10u32.to_le_bytes()),
            status::OBJECT_NOT_FOUND
        );
        assert!(p2p.depends_on(0x10));
        let mut short = [0u8; 8];
        assert_eq!(p2p.register(&mut short, false), status::INVALID_ARGUMENT);
        assert_eq!(p2p.unregister(&[0u8; 2]), status::INVALID_ARGUMENT);
    }
}
