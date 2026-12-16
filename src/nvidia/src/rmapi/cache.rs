//! The control cache of the RM API (`rmapi_cache.c` of the matching public source; closed
//! symbols `_nv054213rm` init, `_nv054212rm` get, `_nv015926rm` cacheable get, `_nv015924rm`
//! get by input, `_nv054205rm` free of one GPU's entries).
//!
//! Rules, each executed on the original (`tools/check_rmapi_binary.py`, case
//! `gpu-control-cache`, replayed by `rmapi::gpu_tests`):
//!
//! * A command is cacheable when its table record carries flag 0x400 (CACHEABLE) or
//!   0x20000 (CACHEABLE_BY_INPUT), no access right and not flag 0x80 (INTERNAL), and the
//!   mode word is not 0.
//! * The lookup runs in `_nv015942rm` after the NULL-command, the `flags & 3` and the
//!   client-exists checks, when the declared size equals the table size and a pointer is
//!   given. A hit ends the request with status 0. The calling file, the object's class and
//!   existence beyond its GPU attribute, the serialization flag and the state of the GPU
//!   are not looked at.
//! * Key: (GPU instance, command). The GPU instance comes from a map of (client, object)
//!   that device and subdevice allocations fill and their release (and the client's)
//!   empties. Commands of class 0 use the system-wide instance 0x20 and no object.
//! * Privilege on a hit: flag 4 needs an administrator; a record without flags 4, 8 and
//!   0x80 is kernel-only and never hits for a user.
//! * A miss runs the normal path; a reply with status 0 is stored when its key has no entry
//!   (an existing entry is never replaced).
//! * By input: only commands with a handler hit. 0x20808159 keeps one value per index; a
//!   request hits when every index it names is stored, otherwise the handler answers the
//!   whole request and the indexes not yet stored are added.
//! * Mode 1 is the initializer's default (registry `RmEnableCacheableControls` can replace
//!   it [D]); 2 (verify only) never hits and stores only new entries; 0 disables both.
//! * `rmapiControlCacheFreeAllCacheForGpu` empties one instance; the original calls it at
//!   state destroy, the non-persistent variant at state unload [S].
//!
//! Storage here is fixed: replies longer than [`ENTRY_BYTES`] and more than [`ENTRIES`]
//! entries are not stored and keep reaching their handler.
use crate::rmapi::control_access::PrivLevel;
use crate::rmapi::control_table::ControlMethod;

pub const MODE_DISABLED: u32 = 0;
pub const MODE_ENABLED: u32 = 1;
pub const MODE_VERIFY_ONLY: u32 = 2;
/// `NV_MAX_DEVICES`: the instance of system-wide commands.
pub const SYSTEM_INSTANCE: u8 = 0x20;
pub const FLAG_PRIVILEGED: u32 = 0x4;
pub const FLAG_NON_PRIVILEGED: u32 = 0x8;
pub const FLAG_INTERNAL: u32 = 0x80;
pub const FLAG_CACHEABLE: u32 = 0x400;
pub const FLAG_CACHEABLE_BY_INPUT: u32 = 0x2_0000;
pub const ENTRY_BYTES: usize = 256;
pub const ENTRIES: usize = 48;
/// The by-input command with a handler here (closed-only, 332 bytes).
pub const CMD_BYTE_TABLE: u32 = 0x2080_8159;
const BYTE_TABLE_ENTRIES: usize = 0x29;
const INSTANCES: usize = SYSTEM_INSTANCE as usize + 1;

/// One stored reply. Fields are written in place and bytes are moved one at a time: the
/// kernel build of this crate must not call `memcpy` or `memset`.
struct Entry {
    used: bool,
    instance: u8,
    cmd: u32,
    flags: u32,
    len: u16,
    data: [u8; ENTRY_BYTES],
}

/// Values of 0x20808159 stored for one GPU instance.
#[derive(Clone, Copy)]
struct ByteTable {
    present: bool,
    valid: [bool; BYTE_TABLE_ENTRIES],
    value: [u32; BYTE_TABLE_ENTRIES],
}

const UNUSED: Entry = Entry {
    used: false,
    instance: 0,
    cmd: 0,
    flags: 0,
    len: 0,
    data: [0; ENTRY_BYTES],
};

const NO_BYTES: ByteTable = ByteTable {
    present: false,
    valid: [false; BYTE_TABLE_ENTRIES],
    value: [0; BYTE_TABLE_ENTRIES],
};

pub struct ControlCache {
    pub mode: u32,
    entries: [Entry; ENTRIES],
    byte_tables: [ByteTable; INSTANCES],
}

fn word(params: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes(params[offset..offset + 4].try_into().unwrap())
}

/// `rmapiControlIsCacheable` for a request from user space.
pub fn cacheable(method: &ControlMethod, mode: u32) -> bool {
    mode != MODE_DISABLED
        && method.flags & (FLAG_CACHEABLE | FLAG_CACHEABLE_BY_INPUT) != 0
        && method.access_right == 0
        && method.flags & FLAG_INTERNAL == 0
}

/// The (index, value) pairs of a 0x20808159 block, when its count and indexes are valid.
fn byte_table_indexes(params: &[u8]) -> Option<impl Iterator<Item = (usize, usize)> + '_> {
    if params.len() < 4 {
        return None;
    }
    let count = word(params, 0) as usize;
    let needed = count.checked_mul(8).and_then(|n| n.checked_add(4))?;
    if count == 0 || count > BYTE_TABLE_ENTRIES || params.len() < needed {
        return None;
    }
    if (0..count).any(|entry| word(params, 4 + 8 * entry) as usize >= BYTE_TABLE_ENTRIES) {
        return None;
    }
    Some((0..count).map(|entry| (entry, word(params, 4 + 8 * entry) as usize)))
}

impl Default for ControlCache {
    fn default() -> Self {
        Self::new()
    }
}

impl ControlCache {
    pub const fn new() -> Self {
        Self {
            mode: MODE_ENABLED,
            entries: [UNUSED; ENTRIES],
            byte_tables: [NO_BYTES; INSTANCES],
        }
    }

    fn find(&self, instance: u8, cmd: u32) -> Option<&Entry> {
        self.entries
            .iter()
            .find(|entry| entry.used && entry.instance == instance && entry.cmd == cmd)
    }

    /// Whether a request for `method` under key `instance` could be answered: the entry
    /// exists and the caller may see it. A by-input request still needs its indexes.
    pub fn may_hit(&self, instance: u8, method: &ControlMethod, admin: bool) -> bool {
        if self.mode != MODE_ENABLED || !method.privilege_allows(PrivLevel::of_user(admin)) {
            return false;
        }
        if method.flags & FLAG_CACHEABLE != 0 {
            self.find(instance, method.id).is_some()
        } else {
            method.id == CMD_BYTE_TABLE
                && self
                    .byte_tables
                    .get(usize::from(instance))
                    .is_some_and(|table| table.present)
        }
    }

    /// `rmapiControlCacheGet`: fills `params` and returns true on a hit.
    pub fn get(
        &self,
        instance: u8,
        method: &ControlMethod,
        admin: bool,
        params: &mut [u8],
    ) -> bool {
        // A prepare-time may_hit is only a hint: recheck permissions and
        // resolve the entry here, but do not scan the reply cache twice.
        if self.mode != MODE_ENABLED || !method.privilege_allows(PrivLevel::of_user(admin)) {
            return false;
        }
        if method.flags & FLAG_CACHEABLE != 0 {
            let Some(entry) = self.find(instance, method.id) else {
                return false;
            };
            let len = usize::from(entry.len);
            if len == 0 || len > params.len() {
                return false;
            }
            for (target, source) in params[..len].iter_mut().zip(&entry.data[..len]) {
                *target = core::hint::black_box(*source);
            }
            return true;
        }
        if method.id != CMD_BYTE_TABLE {
            return false;
        }
        let Some(table) = self.byte_tables.get(usize::from(instance)) else {
            return false;
        };
        if !table.present || byte_table_indexes(params).is_none() {
            return false;
        }
        let count = word(params, 0) as usize;
        if !(0..count).all(|entry| table.valid[word(params, 4 + 8 * entry) as usize]) {
            return false;
        }
        for entry in 0..count {
            let index = word(params, 4 + 8 * entry) as usize;
            params[8 + 8 * entry..12 + 8 * entry]
                .copy_from_slice(&table.value[index].to_le_bytes());
        }
        true
    }

    /// `rmapiControlCacheSet` after a reply with status 0. Returns false when an entry
    /// existed and held something else (the original logs an assertion and keeps its entry).
    pub fn set(&mut self, instance: u8, method: &ControlMethod, params: &[u8]) -> bool {
        if self.mode == MODE_DISABLED || usize::from(instance) >= INSTANCES {
            return true;
        }
        if method.flags & FLAG_CACHEABLE != 0 {
            if let Some(entry) = self.find(instance, method.id) {
                return entry.data[..usize::from(entry.len)] == *params;
            }
            if params.is_empty() || params.len() > ENTRY_BYTES {
                return true;
            }
            if let Some(slot) = self.entries.iter_mut().find(|slot| !slot.used) {
                slot.used = true;
                slot.instance = instance;
                slot.cmd = method.id;
                slot.flags = method.flags;
                slot.len = params.len() as u16;
                for (target, source) in slot.data.iter_mut().zip(params) {
                    *target = core::hint::black_box(*source);
                }
            }
            return true;
        }
        if method.id != CMD_BYTE_TABLE {
            return true;
        }
        let Some(indexes) = byte_table_indexes(params) else {
            return true;
        };
        let table = &mut self.byte_tables[usize::from(instance)];
        table.present = true;
        let mut same = true;
        for (entry, index) in indexes {
            let value = word(params, 8 + 8 * entry);
            if table.valid[index] {
                same &= table.value[index] == value;
            } else {
                table.valid[index] = true;
                table.value[index] = value;
            }
        }
        same
    }

    /// `rmapiControlCacheFreeAllCacheForGpu` `_nv054205rm`.
    pub fn flush(&mut self, instance: u8) {
        for slot in self.entries.iter_mut() {
            if slot.used && slot.instance == instance {
                slot.used = false;
            }
        }
        if let Some(table) = self.byte_tables.get_mut(usize::from(instance)) {
            table.present = false;
            for valid in table.valid.iter_mut() {
                *valid = core::hint::black_box(false);
            }
        }
    }

    pub fn len(&self) -> usize {
        self.entries.iter().filter(|entry| entry.used).count()
    }
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
    /// Flags stored with an entry (the original validates privilege against them).
    pub fn stored_flags(&self, instance: u8, cmd: u32) -> Option<u32> {
        self.find(instance, cmd).map(|entry| entry.flags)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rmapi::server::control_info;

    #[test]
    fn first_reply_wins_and_flush_forgets() {
        let mut cache = ControlCache::new();
        let arch = control_info(0x2080_1701).unwrap();
        assert!(cacheable(arch, cache.mode));
        let mut block = [0xa5u8; 16];
        assert!(!cache.get(0, arch, false, &mut block));
        assert!(cache.set(0, arch, &[1; 16]));
        assert!(!cache.set(0, arch, &[2; 16]));
        assert!(cache.get(0, arch, false, &mut block));
        assert_eq!(block, [1; 16]);
        assert!(!cache.get(1, arch, false, &mut block));
        cache.mode = MODE_VERIFY_ONLY;
        assert!(!cache.get(0, arch, false, &mut block));
        cache.mode = MODE_ENABLED;
        cache.flush(0);
        assert!(!cache.get(0, arch, false, &mut block));
        assert!(cache.is_empty());
    }

    #[test]
    fn cached_reply_keeps_permission_and_instance_checks() {
        let mut cache = ControlCache::new();
        let mut method = *control_info(0x2080_1701).unwrap();
        method.flags = FLAG_CACHEABLE | FLAG_PRIVILEGED;
        assert!(cache.set(0, &method, &[7; 16]));
        let mut out = [0xa5; 16];
        assert!(!cache.may_hit(0, &method, false));
        assert!(!cache.get(0, &method, false, &mut out));
        assert_eq!(out, [0xa5; 16]);
        assert!(!cache.get(1, &method, true, &mut out));
        assert!(!cache.get(0, &method, true, &mut out[..8]));
        assert!(cache.may_hit(0, &method, true));
        assert!(cache.get(0, &method, true, &mut out));
        assert_eq!(out, [7; 16]);
        cache.flush(0);
        assert!(!cache.get(0, &method, true, &mut out));
        let indexed = control_info(CMD_BYTE_TABLE).unwrap();
        assert!(!cache.get(u8::MAX, indexed, true, &mut out));
    }

    #[test]
    fn not_cacheable_without_the_flags() {
        // 0x800292 carries neither flag; 0x800289 neither.
        for command in [0x80_0292, 0x80_0289, 0x2080_220c] {
            assert!(!cacheable(control_info(command).unwrap(), MODE_ENABLED));
        }
        assert!(!cacheable(
            control_info(0x2080_1701).unwrap(),
            MODE_DISABLED
        ));
    }

    #[test]
    fn byte_table_hits_per_index() {
        let mut cache = ControlCache::new();
        let method = control_info(CMD_BYTE_TABLE).unwrap();
        let mut block = [0u8; 332];
        block[0] = 2;
        block[4] = 7;
        block[8] = 0x11;
        block[12] = 8;
        block[16] = 0x22;
        assert!(!cache.get(0, method, false, &mut block));
        assert!(cache.set(0, method, &block));
        let mut query = [0xa5u8; 332];
        query[..8].copy_from_slice(&[1, 0, 0, 0, 8, 0, 0, 0]);
        assert!(cache.get(0, method, false, &mut query));
        assert_eq!(&query[8..12], &[0x22, 0, 0, 0]);
        query[4] = 9;
        assert!(!cache.get(0, method, false, &mut query));
    }

    #[test]
    fn byte_table_short_params_do_not_panic() {
        let mut cache = ControlCache::new();
        let method = control_info(CMD_BYTE_TABLE).unwrap();
        let mut block = [0u8; 332];
        block[0] = 1;
        block[4] = 0;
        block[8] = 0x55;
        assert!(cache.set(0, method, &block));

        let mut empty: [u8; 0] = [];
        assert!(!cache.get(0, method, false, &mut empty));
        assert!(cache.set(0, method, &empty));

        let mut short = [1u8; 3];
        assert!(!cache.get(0, method, false, &mut short));
        assert!(cache.set(0, method, &short));
    }
}
