//! Per-GPU RM control response cache matching stock 620.73.04 `rmapi_cache.c`,
//! `rmapi_cache_handlers.c`, and CPU-RM static capability tables (`g_*_nvoc.c`).
//!
//! Only strictly GPU-lifetime-immutable controls (or immutable `GET_INFO` indices) with
//! `accessRight == 0` are cached, after all host-side patches (`kernel_view`,
//! `patch_fb_caps_gsp`, `answer_cpu_rm_entries`) have been applied. Valid all-zero.

use crate::le::idx;

const WHOLE_SLOTS: usize = 48;
const WHOLE_MAX_BYTES: usize = 512;
const KEYED_SLOTS: usize = 128;
const KEYED_MAX_BYTES: usize = 280;
const LARGE_SLOTS: usize = 16;
const LARGE_MAX_BYTES: usize = 2048;
const INFO_SLOTS: usize = 320;
const MAX_INFO_STAGED: usize = 128;
const NVLINK_HDR_BYTES: usize = 40;
/// Sentinel `pre_key` value indicating a conditional whole-reply control satisfied its input
/// pre-condition before the RPC (e.g. `0x0080_1109` / `0x2080_1227` with `bCapsPopulated == 0`).
const WHOLE_PRE_OK: u64 = 0x5748_4f4c_455f_4f4b;

#[inline]
fn rd16(buf: &[u8], off: usize) -> u16 {
    idx::u16(buf, off)
}

#[inline]
fn rd32(buf: &[u8], off: usize) -> u32 {
    idx::u32(buf, off)
}

#[inline]
fn all_zero(buf: &[u8]) -> bool {
    let mut i = 0;
    while i + 8 <= buf.len() {
        if idx::u64(buf, i) != 0 {
            return false;
        }
        i += 8;
    }
    while i < buf.len() {
        if buf[i] != 0 {
            return false;
        }
        i += 1;
    }
    true
}

#[inline]
fn pick_ring_slot(free_idx: Option<usize>, next: &mut usize, cap: usize) -> usize {
    free_idx.unwrap_or_else(|| {
        let i = *next % cap;
        *next = (i + 1) % cap;
        i
    })
}

#[inline]
fn wr32(buf: &mut [u8], off: usize, v: u32) {
    idx::put_u32(buf, off, v);
}

#[derive(Clone, Copy)]
struct WholeSlot {
    cmd: u32,
    len: u16,
    valid: bool,
    data: [u8; WHOLE_MAX_BYTES],
}

impl WholeSlot {
    const fn zeroed() -> Self {
        Self {
            cmd: 0,
            len: 0,
            valid: false,
            data: [0; WHOLE_MAX_BYTES],
        }
    }
}

#[derive(Clone, Copy)]
struct KeyedSlot {
    cmd: u32,
    len: u16,
    valid: bool,
    key: u64,
    data: [u8; KEYED_MAX_BYTES],
}

impl KeyedSlot {
    const fn zeroed() -> Self {
        Self {
            cmd: 0,
            len: 0,
            valid: false,
            key: 0,
            data: [0; KEYED_MAX_BYTES],
        }
    }
}

#[derive(Clone, Copy)]
struct LargeSlot {
    cmd: u32,
    len: u16,
    valid: bool,
    key: u64,
    data: [u8; LARGE_MAX_BYTES],
}

impl LargeSlot {
    const fn zeroed() -> Self {
        Self {
            cmd: 0,
            len: 0,
            valid: false,
            key: 0,
            data: [0; LARGE_MAX_BYTES],
        }
    }
}

#[derive(Clone, Copy, Default)]
struct InfoSlot {
    cmd: u32,
    index: u32,
    data: u32,
    valid: bool,
}

#[repr(u8)]
#[derive(Clone, Copy, PartialEq, Eq)]
enum MigState {
    /// MIG/SMC mode has not yet been confirmed on this GPU (valid all-zero default).
    /// MIG-sensitive shared cache entries stay ineligible until MIG is confirmed disabled.
    Unknown = 0,
    /// Confirmed MIG unsupported (`0x2a == 0`) or disabled (`0x2a == 2`) with no MIG
    /// activation seen since load.
    Disabled = 1,
    /// Latched when MIG is observed active/pending (`0x2a` not in `{0, 2}`) or a MIG
    /// partition/mode control is executed; never returns to `Disabled`.
    Active = 2,
}

/// Fixed-capacity per-GPU RM control cache (valid all-zero, zero heap allocation).
pub struct RmCtrlCache {
    whole: [WholeSlot; WHOLE_SLOTS],
    keyed: [KeyedSlot; KEYED_SLOTS],
    large: [LargeSlot; LARGE_SLOTS],
    info: [InfoSlot; INFO_SLOTS],
    whole_next: usize,
    keyed_next: usize,
    large_next: usize,
    info_next: usize,
    info_stage: [u32; MAX_INFO_STAGED],
    /// Compact cache for `0x2080_3002` (`NVLINK_GET_NVLINK_STATUS`, up to 27,704 B) when the
    /// GPU has no enabled NVLink links (`enabledLinkMask == 0` and all trailing bytes zero).
    nvlink_nolink_hdr: [u8; NVLINK_HDR_BYTES],
    nvlink_nolink_len: u16,
    nvlink_nolink_valid: bool,
    /// Tri-state MIG/SMC observation gate (0 = `Unknown` so all-zero initialization is safe
    /// and never assumes MIG is disabled before `0x2080_0102` index `0x2a` confirms it).
    mig_state: MigState,
}

impl Default for RmCtrlCache {
    fn default() -> Self {
        Self::new()
    }
}

impl RmCtrlCache {
    pub const fn new() -> Self {
        Self {
            whole: [WholeSlot::zeroed(); WHOLE_SLOTS],
            keyed: [KeyedSlot::zeroed(); KEYED_SLOTS],
            large: [LargeSlot::zeroed(); LARGE_SLOTS],
            info: [InfoSlot {
                cmd: 0,
                index: 0,
                data: 0,
                valid: false,
            }; INFO_SLOTS],
            whole_next: 0,
            keyed_next: 0,
            large_next: 0,
            info_next: 0,
            info_stage: [0; MAX_INFO_STAGED],
            nvlink_nolink_hdr: [0; NVLINK_HDR_BYTES],
            nvlink_nolink_len: 0,
            nvlink_nolink_valid: false,
            mig_state: MigState::Unknown,
        }
    }

    #[inline]
    fn mig_known_disabled(&self) -> bool {
        self.mig_state == MigState::Disabled
    }

    #[inline]
    fn note_mig_disabled(&mut self) {
        if self.mig_state == MigState::Unknown {
            self.mig_state = MigState::Disabled;
        }
    }

    /// Attempts to serve `(class, cmd, params)` from cache. Returns `true` on full cache hit.
    #[inline(never)]
    pub fn try_get(&self, class: u32, cmd: u32, params: &mut [u8]) -> bool {
        if class == 0x2080
            && cmd == 0x2080_3002
            && self.nvlink_nolink_valid
            && params.len() == self.nvlink_nolink_len as usize
            && params.len() >= 48
            && all_zero(&params[..NVLINK_HDR_BYTES])
        {
            idx::copy(&mut params[..NVLINK_HDR_BYTES], &self.nvlink_nolink_hdr);
            idx::zero(&mut params[NVLINK_HDR_BYTES..]);
            return true;
        }
        if whole_cacheable_req(class, cmd, params) && params.len() <= WHOLE_MAX_BYTES {
            let want_len = params.len() as u16;
            for slot in &self.whole {
                if slot.valid && slot.cmd == cmd && slot.len == want_len {
                    idx::copy(params, &slot.data[..params.len()]);
                    return true;
                }
            }
            return false;
        }
        if let Some(key) = keyed_cache_key(class, cmd, params) {
            if params.len() <= KEYED_MAX_BYTES {
                let want_len = params.len() as u16;
                for slot in &self.keyed {
                    if slot.valid && slot.cmd == cmd && slot.key == key && slot.len == want_len {
                        idx::copy(params, &slot.data[..params.len()]);
                        return true;
                    }
                }
            }
            return false;
        }
        if let Some(key) = large_cache_key(class, cmd, params, self.mig_known_disabled()) {
            if params.len() <= LARGE_MAX_BYTES {
                let want_len = params.len() as u16;
                for slot in &self.large {
                    if large_slot_matches(cmd, key, want_len, params, slot) {
                        idx::copy(params, &slot.data[..params.len()]);
                        return true;
                    }
                }
            }
        }
        false
    }

    /// Stores a successful (`status == 0`, full `copied_back`) whole-reply or keyed-reply result.
    #[inline(never)]
    pub fn store(&mut self, class: u32, cmd: u32, key_before: Option<u64>, params: &[u8]) {
        if class == 0x2080 && cmd == 0x2080_3002 {
            if key_before == Some(0) && nvlink_status_has_no_links(params) {
                idx::copy(&mut self.nvlink_nolink_hdr, &params[..NVLINK_HDR_BYTES]);
                self.nvlink_nolink_len = params.len() as u16;
                self.nvlink_nolink_valid = true;
            }
            return;
        }
        if whole_cacheable_store(class, cmd, key_before, params) && params.len() <= WHOLE_MAX_BYTES
        {
            let len = params.len() as u16;
            let mut free_idx = None;
            for (i, slot) in self.whole.iter_mut().enumerate() {
                if slot.valid && slot.cmd == cmd && slot.len == len {
                    idx::copy(&mut slot.data[..params.len()], params);
                    return;
                }
                if !slot.valid && free_idx.is_none() {
                    free_idx = Some(i);
                }
            }
            let target = pick_ring_slot(free_idx, &mut self.whole_next, WHOLE_SLOTS);
            let slot = &mut self.whole[target];
            slot.cmd = cmd;
            slot.len = len;
            slot.valid = true;
            idx::copy(&mut slot.data[..params.len()], params);
            return;
        }
        if let Some(key) = key_before.or_else(|| keyed_cache_key(class, cmd, params)) {
            if params.len() <= KEYED_MAX_BYTES && keyed_cache_key(class, cmd, params).is_some() {
                let len = params.len() as u16;
                let mut free_idx = None;
                for (i, slot) in self.keyed.iter_mut().enumerate() {
                    if slot.valid && slot.cmd == cmd && slot.key == key && slot.len == len {
                        idx::copy(&mut slot.data[..params.len()], params);
                        return;
                    }
                    if !slot.valid && free_idx.is_none() {
                        free_idx = Some(i);
                    }
                }
                let target = pick_ring_slot(free_idx, &mut self.keyed_next, KEYED_SLOTS);
                let slot = &mut self.keyed[target];
                slot.cmd = cmd;
                slot.len = len;
                slot.key = key;
                slot.valid = true;
                idx::copy(&mut slot.data[..params.len()], params);
                return;
            }
        }
        if is_large_cacheable(class, cmd)
            && params.len() <= LARGE_MAX_BYTES
            && let Some(key) = key_before
        {
            if cmd == 0x2080_3801 && !self.mig_known_disabled() {
                return;
            }
            if cmd == 0x2080_012f && !ecc_status_all_disabled(params) {
                return;
            }
            let len = params.len() as u16;
            let mut free_idx = None;
            for (i, slot) in self.large.iter_mut().enumerate() {
                if large_slot_matches(cmd, key, len, params, slot) {
                    idx::copy(&mut slot.data[..params.len()], params);
                    scrub_large_slot_padding(cmd, &mut slot.data[..params.len()]);
                    return;
                }
                if !slot.valid && free_idx.is_none() {
                    free_idx = Some(i);
                }
            }
            let target = pick_ring_slot(free_idx, &mut self.large_next, LARGE_SLOTS);
            let slot = &mut self.large[target];
            slot.cmd = cmd;
            slot.len = len;
            slot.key = key;
            slot.valid = true;
            idx::copy(&mut slot.data[..params.len()], params);
            scrub_large_slot_padding(cmd, &mut slot.data[..params.len()]);
        }
    }

    /// Returns the input cache key before executing a control (so in/out fields mutated by
    /// the handler still validate pre-conditions and store under the request key).
    #[inline]
    pub fn pre_key(&self, class: u32, cmd: u32, params: &[u8]) -> Option<u64> {
        if matches!((class, cmd), (0x0080, 0x0080_1109) | (0x2080, 0x2080_1227)) {
            return whole_cacheable_req(class, cmd, params).then_some(WHOLE_PRE_OK);
        }
        if class == 0x2080 && cmd == 0x2080_3002 {
            return (params.len() >= 48
                && params.len() <= u16::MAX as usize
                && all_zero(&params[..NVLINK_HDR_BYTES]))
            .then_some(0);
        }
        keyed_cache_key(class, cmd, params)
            .or_else(|| large_cache_key(class, cmd, params, self.mig_known_disabled()))
    }

    /// Invalidates all keyed cache entries for `cmd` (e.g. `0x9096_0107` after a ZBC table write).
    #[inline]
    pub fn invalidate_keyed(&mut self, cmd: u32) {
        for slot in &mut self.keyed {
            if slot.valid && slot.cmd == cmd {
                slot.valid = false;
            }
        }
    }

    /// Invalidates all whole-reply cache entries for `cmd` (e.g. `0x2080_0131` after `0x2080_0130`).
    #[inline]
    pub fn invalidate_whole(&mut self, cmd: u32) {
        for slot in &mut self.whole {
            if slot.valid && slot.cmd == cmd {
                slot.valid = false;
            }
        }
    }

    /// Invalidates all large cache entries for `cmd` (e.g. `0x2080_3801` if MIG activates).
    #[inline]
    pub fn invalidate_large(&mut self, cmd: u32) {
        for slot in &mut self.large {
            if slot.valid && slot.cmd == cmd {
                slot.valid = false;
            }
        }
    }

    /// Marks MIG/SMC as potentially active on this GPU and evicts MIG-sensitive topology/FB caches.
    #[inline]
    pub fn note_mig_active(&mut self) {
        self.mig_state = MigState::Active;
        self.invalidate_large(0x2080_3801);
        for slot in &mut self.info {
            if slot.valid && is_mig_sensitive_info_index(slot.cmd, slot.index) {
                slot.valid = false;
            }
        }
    }

    /// Attempts to satisfy all `{ index, data }` entries of a `GET_INFO` list (`0x2080_0102`,
    /// `0x2080_1109`, `0x2080_1823`, `0x2080_0810`, `0x2080_1303`, `0x2080_1228`, `0x2080_8159`)
    /// from cached entries plus an optional host-side resolver (`host_value`). Resolves each entry
    /// once into the heap-backed staging buffer and leaves `params` untouched on any miss or
    /// out-of-bounds count.
    #[inline(never)]
    pub fn try_get_info(
        &mut self,
        class: u32,
        cmd: u32,
        params: &mut [u8],
        mut host_value: impl FnMut(u32) -> Option<u32>,
    ) -> bool {
        let Some(max_n) = info_list_max(class, cmd) else {
            return false;
        };
        if params.len() < 4 {
            return false;
        }
        let n = rd32(params, 0) as usize;
        let list_bytes = info_list_bytes(cmd, params.len());
        if n == 0 || n > max_n || n > MAX_INFO_STAGED || n * 8 > list_bytes {
            return false;
        }
        let info = &self.info;
        let mig_known_disabled = self.mig_known_disabled();
        for (i, slot) in self.info_stage.iter_mut().take(n).enumerate() {
            let idx = rd32(params, 4 + i * 8);
            let Some(val) =
                host_value(idx).or_else(|| lookup_info_in(info, mig_known_disabled, cmd, idx))
            else {
                return false;
            };
            *slot = val;
        }
        for (i, &val) in self.info_stage.iter().take(n).enumerate() {
            wr32(params, 4 + i * 8 + 4, val);
        }
        true
    }

    /// Stores all cacheable `{ index, data }` entries from a successful `GET_INFO` reply.
    #[inline(never)]
    pub fn store_info(&mut self, class: u32, cmd: u32, params: &[u8]) {
        let Some(max_n) = info_list_max(class, cmd) else {
            return;
        };
        if params.len() < 4 {
            return;
        }
        let list_bytes = info_list_bytes(cmd, params.len());
        let n = (rd32(params, 0) as usize).min(max_n).min(list_bytes / 8);
        for i in 0..n {
            let idx = rd32(params, 4 + i * 8);
            let val = rd32(params, 4 + i * 8 + 4);
            // NV2080_CTRL_GPU_INFO_INDEX_GPU_SMC_MODE (0x2a): static ONLY when MIG is unsupported
            // (0 = UNSUPPORTED). Confirm `Disabled` on `0` (UNSUPPORTED) or `2` (DISABLED) so
            // MIG-sensitive caches (`0x2080_3801` and FB `0x0a/0x11/0x15/0x1e`) become eligible
            // only once MIG is known off; latch `Active` on enabled/pending (`1`/`3`/other).
            if cmd == 0x2080_0102 && idx == 0x2a {
                match val {
                    0 => {
                        self.insert_info(cmd, idx, val);
                        self.note_mig_disabled();
                    }
                    2 => {
                        self.note_mig_disabled();
                    }
                    _ => {
                        self.note_mig_active();
                    }
                }
                continue;
            }
            if !is_cacheable_info_index(cmd, idx)
                || (!self.mig_known_disabled() && is_mig_sensitive_info_index(cmd, idx))
            {
                continue;
            }
            self.insert_info(cmd, idx, val);
        }
    }

    fn insert_info(&mut self, cmd: u32, idx: u32, val: u32) {
        let mut free_idx = None;
        for (i, slot) in self.info.iter_mut().enumerate() {
            if slot.valid && slot.cmd == cmd && slot.index == idx {
                slot.data = val;
                return;
            }
            if !slot.valid && free_idx.is_none() {
                free_idx = Some(i);
            }
        }
        let target = free_idx.unwrap_or_else(|| {
            let i = self.info_next % INFO_SLOTS;
            self.info_next = (i + 1) % INFO_SLOTS;
            i
        });
        self.info[target] = InfoSlot {
            cmd,
            index: idx,
            data: val,
            valid: true,
        };
    }
}

fn lookup_info_in(
    info: &[InfoSlot; INFO_SLOTS],
    mig_known_disabled: bool,
    cmd: u32,
    idx: u32,
) -> Option<u32> {
    if !mig_known_disabled && is_mig_sensitive_info_index(cmd, idx) {
        return None;
    }
    info.iter()
        .find(|s| s.valid && s.cmd == cmd && s.index == idx)
        .map(|s| s.data)
}

/// Whole-reply GPU-scoped controls marked `RMCTRL_FLAGS_CACHEABLE` or static CPU-RM capabilities
/// in stock 620.73.04 (`g_*_nvoc.c` / `rmapi_cache_handlers.c`): request-side pre-condition check.
fn whole_cacheable_req(class: u32, cmd: u32, params: &[u8]) -> bool {
    match class {
        0x0080 => match cmd {
            0x0080_0280 | 0x0080_0289 | 0x0080_028e | 0x0080_0294 | 0x0080_1307 | 0x0080_1402
            | 0x0080_1713 | 0x0080_1b02 => true,
            // `bCapsPopulated` (+40) must be 0 on input; GSP-RM sets it to 1 in the reply.
            0x0080_1109 => {
                params.len() >= 41 && params[24..40].iter().all(|&b| b == 0) && params[40] == 0
            }
            0x0080_180d => params.len() == 12 && rd32(params, 0) == 8,
            _ => false,
        },
        0x2080 => match cmd {
            0x2080_0111 | 0x2080_0119 | 0x2080_0131 | 0x2080_013f | 0x2080_0156 | 0x2080_0169
            | 0x2080_0170 | 0x2080_017e | 0x2080_01a4 | 0x2080_01e6 | 0x2080_1206 | 0x2080_1213
            | 0x2080_1315 | 0x2080_1352 | 0x2080_1363 | 0x2080_1364 | 0x2080_1701 | 0x2080_1801
            | 0x2080_1803 | 0x2080_182a | 0x2080_182b | 0x2080_1830 | 0x2080_183c | 0x2080_2a09
            | 0x2080_2a0a | 0x2080_3601 | 0x2080_8162 | 0x2080_a084 => true,
            0x2080_1227 => {
                params.len() >= 41 && params[24..40].iter().all(|&b| b == 0) && params[40] == 0
            }
            0x2080_122a => params.len() == 24 && params[0..16].iter().all(|&b| b == 0),
            _ => false,
        },
        _ => false,
    }
}

/// Reply-side store eligibility for whole-reply controls: allows GSP-RM's populated reply
/// (`bCapsPopulated == 1`) on `0x0080_1109` / `0x2080_1227` only when the input request passed
/// `pre_key` (`bCapsPopulated == 0`, default `grRouteInfo == 0`).
fn whole_cacheable_store(class: u32, cmd: u32, key_before: Option<u64>, params: &[u8]) -> bool {
    if matches!((class, cmd), (0x0080, 0x0080_1109) | (0x2080, 0x2080_1227)) {
        return key_before == Some(WHOLE_PRE_OK)
            && params.len() >= 41
            && params[24..40].iter().all(|&b| b == 0)
            && params[40] <= 1;
    }
    whole_cacheable_req(class, cmd, params)
}

/// Returns `true` when a `0x2080_3002` (`NVLINK_GET_NVLINK_STATUS`) reply reports zero enabled
/// links (`enabledLinkMask == 0`, `enabledLinks.masks == [0, 0]`, NVLE disabled, and every byte
/// in `linkInfo[]` / tail zero), matching Stock `common_nvlinkapi.c:840-873` no-NVLink GPUs.
fn nvlink_status_has_no_links(params: &[u8]) -> bool {
    params.len() >= 48
        && params.len() <= u16::MAX as usize
        && rd32(params, 0) == 0
        && rd32(params, 16) == 0
        && rd32(params, 20) == 0
        && rd32(params, 24) == 0
        && rd32(params, 28) == 0
        && params[33] == 0
        && params[34] == 0
        && all_zero(&params[NVLINK_HDR_BYTES..])
}

/// Returns `true` when a `0x2080_012f` (`NV2080_CTRL_CMD_GPU_QUERY_ECC_STATUS`) reply shows ECC
/// disabled across every unit (`enabled == 0`, all error counters == 0) with no poison or
/// uncorrectable errors. Enabling ECC requires a GPU reset, so this reply is GPU-session-static.
fn ecc_status_all_disabled(params: &[u8]) -> bool {
    if params.len() < 64
        || params.len() > LARGE_MAX_BYTES
        || !(params.len() - 24).is_multiple_of(40)
    {
        return false;
    }
    let unit_count = (params.len() - 24) / 40;
    for i in 0..unit_count {
        let base = i * 40;
        if params[base] != 0 || !all_zero(&params[base + 8..base + 40]) {
            return false;
        }
    }
    let tail = params.len() - 24;
    params[tail] == 0 && params[tail + 1] == 0
}

/// Key extraction for `RMCTRL_FLAGS_CACHEABLE_BY_INPUT` and fixed-topology input-keyed queries.
fn keyed_cache_key(class: u32, cmd: u32, params: &[u8]) -> Option<u64> {
    match (class, cmd) {
        (0x0080, 0x0080_1707) if params.len() >= 12 => Some(u64::from(rd32(params, 0))),
        (0x0080, 0x0080_1c02) if params.len() == 12 => Some(u64::from(rd32(params, 8))),
        (0x2080, 0x2080_0110) if params.len() >= 4 => Some(u64::from(rd32(params, 0))),
        (0x2080, 0x2080_0147) if params.len() >= 144 => {
            Some((u64::from(rd32(params, 0)) << 32) | u64::from(rd32(params, 4)))
        }
        (0x2080, 0x2080_2a02) if params.len() >= 4 => Some(u64::from(rd32(params, 0))),
        (0x2080, 0x2080_2a0c) if params.len() >= 4 => Some(u64::from(rd32(params, 0))),
        (0x2080, 0x2080_9001) if params.len() >= 8 => Some(u64::from(rd32(params, 4))),
        (0x2080, 0x2080_9009) if params.len() >= 8 => Some(u64::from(rd32(params, 0))),
        (0x2080, 0x2080_014a) if params.len() >= 8 => {
            Some((u64::from(rd32(params, 0)) << 32) | u64::from(rd32(params, 4)))
        }
        (0x2080, 0x2080_014b) if params.len() >= 5 => {
            Some(u64::from(params[0]) | (u64::from(params[1]) << 8) | (u64::from(params[2]) << 16))
        }
        (0x2080, 0x2080_122b) if params.len() == 24 && params[0..16].iter().all(|&b| b == 0) => {
            Some(u64::from(rd32(params, 16)))
        }
        (0x0073, 0x0073_0107 | 0x0073_0116) if params.len() >= 4 => {
            Some(u64::from(rd32(params, 0)))
        }
        (0x0073, 0x0073_0240) if params.len() >= 8 => {
            Some((u64::from(rd32(params, 0)) << 32) | u64::from(rd32(params, 4)))
        }
        (0x9096, 0x9096_0106) if params.len() >= 12 => Some(u64::from(rd32(params, 8))),
        (0x9096, 0x9096_0107) if params.len() == 56 => {
            Some((u64::from(rd32(params, 52)) << 32) | u64::from(rd32(params, 44)))
        }
        _ => None,
    }
}

const fn is_large_cacheable(class: u32, cmd: u32) -> bool {
    matches!(
        (class, cmd),
        (
            0x2080,
            0x2080_012f | 0x2080_3801 | 0x2080_9064 | 0x2080_a026
        ) | (0x2081, 0x2081_0108)
    )
}

#[inline]
const fn grmgr_query_is_static(qtype: u16) -> bool {
    matches!(qtype, 1 | 2 | 3 | 4 | 6 | 10 | 11)
}

#[inline]
const fn grmgr_query_has_gpc_in(qtype: u16) -> bool {
    matches!(qtype, 2 | 3 | 4 | 10)
}

fn large_cache_key(class: u32, cmd: u32, params: &[u8], mig_known_disabled: bool) -> Option<u64> {
    if params.len() > LARGE_MAX_BYTES {
        return None;
    }
    match (class, cmd) {
        // NV2080_CTRL_CMD_GPU_QUERY_ECC_STATUS (1464/1664/1824 B): keyed by `flags` (+len-20)
        // for default `grRouteInfo == 0` with zeroed input/padding bytes; stored ONLY when all
        // units report `enabled == 0`.
        (0x2080, 0x2080_012f)
            if params.len() >= 64
                && (params.len() - 24).is_multiple_of(40)
                && all_zero(&params[..params.len() - 20])
                && all_zero(&params[params.len() - 16..]) =>
        {
            Some(u64::from(rd32(params, params.len() - 20)))
        }
        // NV2080_CTRL_CMD_GRMGR_GET_GR_FS_INFO (1928 B): non-SMC floorsweeping topology queries
        // when MIG is inactive (`numQueries` @ +0, 96 x 20-byte `queries[]` @ +8).
        // Requires unused trailing entries and input padding to be zero so no caller bytes leak.
        (0x2080, 0x2080_3801)
            if mig_known_disabled
                && params.len() == 1928
                && params[2..8].iter().all(|&b| b == 0) =>
        {
            let count = rd16(params, 0) as usize;
            if count == 0 || count > 96 || !all_zero(&params[8 + count * 20..]) {
                return None;
            }
            let mut h = 0xcbf2_9ce4_8422_2325u64 ^ (count as u64);
            h = h.wrapping_mul(0x1000_0000_01b3);
            for i in 0..count {
                let base = 8 + i * 20;
                let qtype = rd16(params, base);
                if !grmgr_query_is_static(qtype) || !all_zero(&params[base + 2..base + 8]) {
                    return None;
                }
                h ^= u64::from(qtype);
                h = h.wrapping_mul(0x1000_0000_01b3);
                if grmgr_query_has_gpc_in(qtype) {
                    if !all_zero(&params[base + 12..base + 20]) {
                        return None;
                    }
                    h ^= u64::from(rd32(params, base + 8));
                    h = h.wrapping_mul(0x1000_0000_01b3);
                } else if !all_zero(&params[base + 8..base + 20]) {
                    return None;
                }
            }
            Some(h)
        }
        // NV2080_CTRL_CMD_CLK_GET_PUBLIC_DOMAIN_INFO: flags (+0, 0 in), numEntries (+4, 1..=32),
        // entries[i].publicDomain (+8 + i*16). Immutable public -> internal clock domain map.
        (0x2080, 0x2080_9064) if params.len() >= 8 && rd32(params, 0) == 0 => {
            let count = rd32(params, 4) as usize;
            if count == 0 || count > 32 || 8 + count * 16 > params.len() {
                return None;
            }
            let mut h = 0xcbf2_9ce4_8422_2325u64 ^ (count as u64);
            h = h.wrapping_mul(0x1000_0000_01b3);
            for i in 0..count {
                h ^= u64::from(rd32(params, 8 + i * 16));
                h = h.wrapping_mul(0x1000_0000_01b3);
            }
            Some(h)
        }
        // NV2080_CTRL_CMD_PERF_GET_VIRTUAL_PSTATE_INFO (532 B): static VBIOS V-Pstate table
        // keyed by (`virtualPstate`, `index` when `vp == 0`, `flags & 0x1000_0000`, `count`,
        // `domain[0..count]`). Requires zero `clk[i].flags` and zero unused tail entries.
        (0x2080, 0x2080_a026) if params.len() == 532 => {
            let vp = rd32(params, 0);
            let idx = if vp == 0 { rd32(params, 4) } else { 0 };
            let flags = rd32(params, 8);
            let count = rd32(params, 16) as usize;
            if (flags & !0x1000_0000) != 0 || count > 32 || !all_zero(&params[20 + count * 16..]) {
                return None;
            }
            let mut h = 0xcbf2_9ce4_8422_2325u64 ^ u64::from(vp);
            h = h.wrapping_mul(0x1000_0000_01b3);
            h ^= u64::from(idx);
            h = h.wrapping_mul(0x1000_0000_01b3);
            h ^= u64::from(flags);
            h = h.wrapping_mul(0x1000_0000_01b3);
            h ^= count as u64;
            h = h.wrapping_mul(0x1000_0000_01b3);
            for i in 0..count {
                let base = 20 + i * 16;
                if rd32(params, base + 4) != 0 {
                    return None;
                }
                h ^= u64::from(rd32(params, base));
                h = h.wrapping_mul(0x1000_0000_01b3);
            }
            Some(h)
        }
        // NV2081_BINAPI 0x2081_0108: cache only all-zero request payloads (`pre_key` == Some(0));
        // non-zero vGPU/GRID requests are never cached.
        (0x2081, 0x2081_0108) if all_zero(params) => Some(0),
        _ => None,
    }
}

/// Zeroes unused trailing array slots and struct padding bytes in a cached large-reply
/// payload so uninitialized caller bytes can never leak across clients.
fn scrub_large_slot_padding(cmd: u32, data: &mut [u8]) {
    match cmd {
        0x2080_012f if data.len() >= 64 && (data.len() - 24).is_multiple_of(40) => {
            let unit_count = (data.len() - 24) / 40;
            for i in 0..unit_count {
                let base = i * 40;
                idx::zero(&mut data[base + 3..base + 8]);
            }
            let tail = data.len() - 24;
            idx::zero(&mut data[tail + 2..tail + 4]);
        }
        0x2080_3801 if data.len() == 1928 => {
            let count = (rd16(data, 0) as usize).min(96);
            idx::zero(&mut data[2..8]);
            for i in 0..count {
                let base = 8 + i * 20;
                idx::zero(&mut data[base + 2..base + 4]);
            }
            if count < 96 {
                idx::zero(&mut data[8 + count * 20..]);
            }
        }
        0x2080_a026 if data.len() == 532 => {
            let count = (rd32(data, 16) as usize).min(32);
            if count < 32 {
                idx::zero(&mut data[20 + count * 16..]);
            }
        }
        _ => {}
    }
}

/// FB_GET_INFO_V2 indices that reflect per-partition `pMemoryPartitionHeap` / SMC state when MIG
/// is active (`PARTITION_COUNT` `0x04`, `kern_mem_sys_ctrl.c:450,541` `0x0a`/`0x11`/`0x1e`, and
/// `VISTA_RESERVED_HEAP_SIZE` `0x15`): cached only once MIG is confirmed disabled/unsupported and
/// evicted on `note_mig_active()`.
#[inline]
const fn is_mig_sensitive_info_index(cmd: u32, index: u32) -> bool {
    cmd == 0x2080_1303 && matches!(index, 0x04 | 0x0a | 0x11 | 0x15 | 0x1e)
}

fn large_slot_matches(cmd: u32, key: u64, want_len: u16, params: &[u8], slot: &LargeSlot) -> bool {
    if !slot.valid || slot.cmd != cmd || slot.len != want_len || slot.key != key {
        return false;
    }
    match cmd {
        0x2080_9064 => {
            let count = rd32(params, 4) as usize;
            if rd32(&slot.data, 4) != count as u32 || 8 + count * 16 > params.len() {
                return false;
            }
            for i in 0..count {
                if rd32(params, 8 + i * 16) != rd32(&slot.data, 8 + i * 16) {
                    return false;
                }
            }
        }
        0x2080_a026 => {
            let vp = rd32(params, 0);
            if rd32(&slot.data, 0) != vp {
                return false;
            }
            if vp == 0 && rd32(params, 4) != rd32(&slot.data, 4) {
                return false;
            }
            if (rd32(params, 8) & 0x1000_0000) != (rd32(&slot.data, 8) & 0x1000_0000) {
                return false;
            }
            let count = rd32(params, 16) as usize;
            if count > 32 || rd32(&slot.data, 16) != count as u32 {
                return false;
            }
            for i in 0..count {
                if rd32(params, 20 + i * 16) != rd32(&slot.data, 20 + i * 16) {
                    return false;
                }
            }
        }
        0x2080_3801 => {
            let count = rd16(params, 0) as usize;
            if count == 0 || count > 96 || rd16(&slot.data, 0) as usize != count {
                return false;
            }
            for i in 0..count {
                let base = 8 + i * 20;
                let qtype = rd16(params, base);
                if rd16(&slot.data, base) != qtype {
                    return false;
                }
                if grmgr_query_has_gpc_in(qtype)
                    && rd32(params, base + 8) != rd32(&slot.data, base + 8)
                {
                    return false;
                }
            }
        }
        _ => {}
    }
    true
}

/// Available payload bytes for `{ index, data }` entries. For `0x2080_1228`
/// (`NV2080_CTRL_GR_GET_INFO_V2_PARAMS`), reserves the trailing 16-byte `grRouteInfo`.
const fn info_list_bytes(cmd: u32, params_len: usize) -> usize {
    if cmd == 0x2080_1228 {
        params_len.saturating_sub(20)
    } else {
        params_len.saturating_sub(4)
    }
}

const fn info_list_max(class: u32, cmd: u32) -> Option<usize> {
    if class != 0x2080 {
        return None;
    }
    match cmd {
        0x2080_0102 => Some(73),
        0x2080_0810 => Some(15),
        0x2080_1109 => Some(60),
        0x2080_1228 => Some(63),
        0x2080_1303 => Some(128),
        0x2080_1823 => Some(52),
        0x2080_8159 => Some(41),
        _ => None,
    }
}

/// Exact set of cacheable `{ index }` values from stock 620.73.04 `rmapi_cache.c:645-750`
/// plus strictly static topology/capability fields verified against `ogkm-620.73.04`.
pub const fn is_cacheable_info_index(cmd: u32, index: u32) -> bool {
    match cmd {
        // _isGpuGetInfoIndexCacheable + static R620 GPU capability indices
        // (0x2a GPU_SMC_MODE is cached conditionally in `store_info` only when value == 0 UNSUPPORTED).
        0x2080_0102 => matches!(
            index,
            0x01 | 0x02
                | 0x04
                | 0x12
                | 0x13
                | 0x1b
                | 0x1f
                | 0x22
                | 0x23
                | 0x24
                | 0x25
                | 0x27
                | 0x28
                | 0x29
                | 0x2b
                | 0x2c
                | 0x2d
                | 0x2f
                | 0x30
                | 0x34
                | 0x35
                | 0x36
                | 0x37
                | 0x3a
                | 0x3b
                | 0x3c
                | 0x3d
                | 0x3f
                | 0x41
                | 0x42
                | 0x43
                | 0x44
                | 0x45
                | 0x46
                | 0x47
                | 0x48
        ),
        // _isFifoGetInfoIndexCacheable
        0x2080_1109 => matches!(index, 0x00..=0x05),
        // _kgraphicsCtrlCmdGrGetInfoV2 reads KGRAPHICS_STATIC_INFO (immutable per GPU/GR0)
        0x2080_1228 => true,
        // _isBusGetInfoIndexCacheable + static GPU GART/MSI/sysmem-connection indices
        // (excludes dynamic link status / current PCIe Gen / error counters).
        0x2080_1823 => matches!(
            index,
            0x00 | 0x01
                | 0x02
                | 0x06
                | 0x0b
                | 0x0c
                | 0x0d
                | 0x0e
                | 0x0f
                | 0x10
                | 0x13
                | 0x2c
                | 0x2e
                | 0x31
                | 0x32
                | 0x33
        ),
        // _isVbiosGetInfoIndexCacheable
        0x2080_0810 => matches!(index, 0x00 | 0x01),
        // _isFBGetInfoIndexCacheable + static FB topology/carveout indices
        // (excludes dynamic heap/BAR1 free, largest free, offline, protected, reclaimable).
        0x2080_1303 => matches!(
            index,
            0x01 | 0x02
                | 0x04
                | 0x05
                | 0x06
                | 0x07
                | 0x08
                | 0x0a
                | 0x0b
                | 0x0c
                | 0x0d
                | 0x0e
                | 0x0f
                | 0x10
                | 0x11
                | 0x14
                | 0x15
                | 0x17
                | 0x18
                | 0x19
                | 0x1a
                | 0x1b
                | 0x1c
                | 0x1e
                | 0x20
                | 0x21
                | 0x22
                | 0x23
                | 0x24
                | 0x25
                | 0x26
                | 0x28
                | 0x29
                | 0x2a
                | 0x2b
                | 0x2c
                | 0x2d
                | 0x2e
                | 0x2f
                | 0x30
                | 0x31
                | 0x32
                | 0x35
                | 0x36
                | 0x37
                | 0x38
                | 0x39
                | 0x3a
                | 0x3b
                | 0x3c..=0x43
        ),
        // RMCTRL_FLAGS_PERSISTENT_CACHEABLE | RMCTRL_FLAGS_CACHEABLE_BY_INPUT (BYTE_TABLE, 41 entries)
        0x2080_8159 => index < 41,
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    extern crate alloc;

    use super::*;
    use alloc::{boxed::Box, vec};

    #[test]
    fn whole_and_keyed_cache_roundtrip_and_class_isolation() {
        let mut cache = RmCtrlCache::new();
        let mut out = [0u8; 16];
        assert!(!cache.try_get(0x2080, 0x2080_1701, &mut out));

        let reply = [0x11u8; 16];
        cache.store(0x2080, 0x2080_1701, None, &reply);
        assert!(cache.try_get(0x2080, 0x2080_1701, &mut out));
        assert_eq!(out, reply);

        // Wrong class must not hit the cache.
        let mut wrong = [0u8; 16];
        assert!(!cache.try_get(0x0080, 0x2080_1701, &mut wrong));

        // Keyed control: separate entries per key.
        let mut gid0 = [0u8; 268];
        wr32(&mut gid0, 0, 0);
        wr32(&mut gid0, 4, 2);
        let k0 = cache.pre_key(0x2080, 0x2080_014a, &gid0);
        wr32(&mut gid0, 8, 16);
        gid0[12] = 0xaa;
        cache.store(0x2080, 0x2080_014a, k0, &gid0);

        let mut gid1 = [0u8; 268];
        wr32(&mut gid1, 0, 0);
        wr32(&mut gid1, 4, 0);
        assert!(!cache.try_get(0x2080, 0x2080_014a, &mut gid1));

        wr32(&mut gid1, 4, 2);
        assert!(cache.try_get(0x2080, 0x2080_014a, &mut gid1));
        assert_eq!(rd32(&gid1, 8), 16);
        assert_eq!(gid1[12], 0xaa);
    }

    #[test]
    fn get_info_cache_respects_dynamic_and_partial_misses() {
        let mut cache = RmCtrlCache::new();
        let mut reply = [0u8; 420];
        wr32(&mut reply, 0, 3);
        wr32(&mut reply, 4, 0x0f); // BUS_NUMBER (cacheable)
        wr32(&mut reply, 8, 0xb3);
        wr32(&mut reply, 12, 0x07); // PCIE_GPU_LINK_CTRL_STATUS (NOT cacheable)
        wr32(&mut reply, 16, 0x1234);
        wr32(&mut reply, 20, 0x2c); // DOMAIN_NUMBER (cacheable)
        wr32(&mut reply, 24, 0x0);
        cache.store_info(0x2080, 0x2080_1823, &reply);

        // Requesting cached + host-resolved succeeds without mutating on miss.
        let mut req_ok = [0u8; 420];
        wr32(&mut req_ok, 0, 2);
        wr32(&mut req_ok, 4, 0x0f);
        wr32(&mut req_ok, 12, 0x03); // host link cap
        assert!(cache.try_get_info(0x2080, 0x2080_1823, &mut req_ok, |idx| {
            (idx == 0x03).then_some(0xdead_beef)
        }));
        assert_eq!(rd32(&req_ok, 8), 0xb3);
        assert_eq!(rd32(&req_ok, 16), 0xdead_beef);

        // Requesting uncached dynamic index 0x07 misses without partial overwrite.
        let mut req_miss = [0u8; 420];
        wr32(&mut req_miss, 0, 2);
        wr32(&mut req_miss, 4, 0x0f);
        wr32(&mut req_miss, 12, 0x07);
        assert!(!cache.try_get_info(0x2080, 0x2080_1823, &mut req_miss, |_| None));
        assert_eq!(rd32(&req_miss, 8), 0);
    }

    #[test]
    fn extended_cache_controls_and_ring_eviction() {
        let mut cache = RmCtrlCache::new();

        // 0x0080_180d: whole-cached only for host-visible params (size=12, word0=8).
        let mut p180d = [0u8; 12];
        wr32(&mut p180d, 0, 8);
        let k_whole = cache.pre_key(0x0080, 0x0080_180d, &p180d);
        wr32(&mut p180d, 4, 0x55aa);
        cache.store(0x0080, 0x0080_180d, k_whole, &p180d);
        let mut p180d_req = [0u8; 12];
        wr32(&mut p180d_req, 0, 8);
        assert!(cache.try_get(0x0080, 0x0080_180d, &mut p180d_req));
        assert_eq!(rd32(&p180d_req, 4), 0x55aa);

        // 0x2080_1228 (GR_GET_INFO_V2, max 63 entries in 524-byte struct).
        let mut gr_reply = [0u8; 524];
        wr32(&mut gr_reply, 0, 2);
        wr32(&mut gr_reply, 4, 0x01);
        wr32(&mut gr_reply, 8, 0x1234);
        wr32(&mut gr_reply, 12, 0x3e);
        wr32(&mut gr_reply, 16, 0xabcd);
        cache.store_info(0x2080, 0x2080_1228, &gr_reply);

        let mut gr_req = [0u8; 524];
        wr32(&mut gr_req, 0, 2);
        wr32(&mut gr_req, 4, 0x01);
        wr32(&mut gr_req, 12, 0x3e);
        assert!(cache.try_get_info(0x2080, 0x2080_1228, &mut gr_req, |_| None));
        assert_eq!(rd32(&gr_req, 8), 0x1234);
        assert_eq!(rd32(&gr_req, 16), 0xabcd);

        // Ring eviction for KEYED_SLOTS (> 64 distinct keys): newest replaces oldest and hits.
        for i in 0..(KEYED_SLOTS + 4) {
            let mut zbc = [0u8; 20];
            wr32(&mut zbc, 8, i as u32); // tableType (IN)
            let k = cache.pre_key(0x9096, 0x9096_0106, &zbc);
            wr32(&mut zbc, 0, (i as u32) + 100); // indexStart (OUT)
            cache.store(0x9096, 0x9096_0106, k, &zbc);
        }
        let mut zbc_old = [0u8; 20];
        wr32(&mut zbc_old, 8, 0);
        assert!(!cache.try_get(0x9096, 0x9096_0106, &mut zbc_old));
        let mut zbc_new = [0u8; 20];
        wr32(&mut zbc_new, 8, (KEYED_SLOTS + 3) as u32);
        assert!(cache.try_get(0x9096, 0x9096_0106, &mut zbc_new));
        assert_eq!(rd32(&zbc_new, 0), (KEYED_SLOTS + 3 + 100) as u32);

        // 0x9096_0107 (ZBC entry): keyed by (tableType, index) and invalidated by write.
        let mut zbc_e = [0u8; 56];
        wr32(&mut zbc_e, 44, 5); // index
        wr32(&mut zbc_e, 52, 1); // tableType
        let k_e = cache.pre_key(0x9096, 0x9096_0107, &zbc_e);
        wr32(&mut zbc_e, 0, 0xdead_beef);
        wr32(&mut zbc_e, 48, 1);
        cache.store(0x9096, 0x9096_0107, k_e, &zbc_e);

        let mut zbc_req = [0u8; 56];
        wr32(&mut zbc_req, 44, 5);
        wr32(&mut zbc_req, 52, 1);
        assert!(cache.try_get(0x9096, 0x9096_0107, &mut zbc_req));
        assert_eq!(rd32(&zbc_req, 0), 0xdead_beef);

        cache.invalidate_keyed(0x9096_0107);
        let mut zbc_miss = [0u8; 56];
        wr32(&mut zbc_miss, 44, 5);
        wr32(&mut zbc_miss, 52, 1);
        assert!(!cache.try_get(0x9096, 0x9096_0107, &mut zbc_miss));

        // 0x2080_1206 (GR_GET_ZCULL_INFO, 40 B) and 0x2080_1315 (FB_GET_GPU_CACHE_INFO, 16 B).
        let mut zcull = [0u8; 40];
        wr32(&mut zcull, 0, 128);
        wr32(&mut zcull, 36, 64);
        cache.store(0x2080, 0x2080_1206, None, &zcull);
        let mut zcull_out = [0u8; 40];
        assert!(cache.try_get(0x2080, 0x2080_1206, &mut zcull_out));
        assert_eq!(rd32(&zcull_out, 0), 128);
        assert_eq!(rd32(&zcull_out, 36), 64);

        let mut fb_cache = [0u8; 16];
        wr32(&mut fb_cache, 4, 1);
        cache.store(0x2080, 0x2080_1315, None, &fb_cache);
        let mut fb_cache_out = [0u8; 16];
        assert!(cache.try_get(0x2080, 0x2080_1315, &mut fb_cache_out));
        assert_eq!(rd32(&fb_cache_out, 4), 1);

        // 0x0080_1c02 (NVDEC_GET_CAPS_V2, 12 B): keyed by instanceId (+8).
        let mut nvdec0 = [0u8; 12];
        wr32(&mut nvdec0, 8, 0);
        let k_nv0 = cache.pre_key(0x0080, 0x0080_1c02, &nvdec0);
        nvdec0[0] = 0x5a;
        cache.store(0x0080, 0x0080_1c02, k_nv0, &nvdec0);
        let mut nvdec_req0 = [0u8; 12];
        wr32(&mut nvdec_req0, 8, 0);
        assert!(cache.try_get(0x0080, 0x0080_1c02, &mut nvdec_req0));
        assert_eq!(nvdec_req0[0], 0x5a);
        let mut nvdec_req1 = [0u8; 12];
        wr32(&mut nvdec_req1, 8, 1);
        assert!(!cache.try_get(0x0080, 0x0080_1c02, &mut nvdec_req1));

        // 0x2080_0131 compute mode rules cache + invalidation by 0x2080_0130.
        let mut cm = [0u8; 4];
        wr32(&mut cm, 0, 1);
        cache.store(0x2080, 0x2080_0131, None, &cm);
        let mut cm_out = [0u8; 4];
        assert!(cache.try_get(0x2080, 0x2080_0131, &mut cm_out));
        assert_eq!(rd32(&cm_out, 0), 1);
        cache.invalidate_whole(0x2080_0131);
        assert!(!cache.try_get(0x2080, 0x2080_0131, &mut cm_out));

        // Read-only static controls: 0x2080_9001 (keyed by dom_type @ +4),
        // 0x2080_9009 (keyed by flags @ +0), 0x2080_a084 (whole 4 B).
        let mut clk0 = [0u8; 8];
        wr32(&mut clk0, 4, 0);
        let k_clk0 = cache.pre_key(0x2080, 0x2080_9001, &clk0);
        wr32(&mut clk0, 0, 0x003c_0037);
        cache.store(0x2080, 0x2080_9001, k_clk0, &clk0);
        let mut clk0_out = [0u8; 8];
        wr32(&mut clk0_out, 4, 0);
        assert!(cache.try_get(0x2080, 0x2080_9001, &mut clk0_out));
        assert_eq!(rd32(&clk0_out, 0), 0x003c_0037);
        let mut clk1_out = [0u8; 8];
        wr32(&mut clk1_out, 4, 1);
        assert!(!cache.try_get(0x2080, 0x2080_9001, &mut clk1_out));

        let mut perf_caps = [0u8; 4];
        wr32(&mut perf_caps, 0, 0x0100_0001);
        cache.store(0x2080, 0x2080_a084, None, &perf_caps);
        let mut perf_caps_out = [0u8; 4];
        assert!(cache.try_get(0x2080, 0x2080_a084, &mut perf_caps_out));
        assert_eq!(rd32(&perf_caps_out, 0), 0x0100_0001);

        // Static FB_GET_INFO_V2 indices (e.g. 0x0b BUS_WIDTH, 0x1b L2CACHE_SIZE) cache while
        // dynamic heap/BAR1 indices (0x09, 0x12, 0x16, 0x1d) never cache.
        let mut fb_info = [0u8; 4 + 2 * 8];
        wr32(&mut fb_info, 0, 2);
        wr32(&mut fb_info, 4, 0x0b);
        wr32(&mut fb_info, 8, 384);
        wr32(&mut fb_info, 12, 0x1b);
        wr32(&mut fb_info, 16, 73728);
        cache.store_info(0x2080, 0x2080_1303, &fb_info);
        let mut fb_req = [0u8; 4 + 2 * 8];
        wr32(&mut fb_req, 0, 2);
        wr32(&mut fb_req, 4, 0x0b);
        wr32(&mut fb_req, 12, 0x1b);
        assert!(cache.try_get_info(0x2080, 0x2080_1303, &mut fb_req, |_| None));
        assert_eq!(rd32(&fb_req, 8), 384);
        assert_eq!(rd32(&fb_req, 16), 73728);
        assert!(!is_cacheable_info_index(0x2080_1303, 0x09));
        assert!(!is_cacheable_info_index(0x2080_1303, 0x16));
        assert!(!is_cacheable_info_index(0x2080_1303, 0x1d));

        // 320 INFO_SLOTS holds >256 unique GET_INFO indices without eviction thrashing.
        // 0x2080_1228 carries a trailing 16-byte `grRouteInfo`, so a 1-entry buffer is >= 28 B.
        for idx in 0..300u32 {
            let mut g_in = [0u8; 4 + 8 + 16];
            wr32(&mut g_in, 0, 1);
            wr32(&mut g_in, 4, idx);
            wr32(&mut g_in, 8, 0x7000 + idx);
            cache.store_info(0x2080, 0x2080_1228, &g_in);
        }
        let mut g_first = [0u8; 4 + 8 + 16];
        wr32(&mut g_first, 0, 1);
        wr32(&mut g_first, 4, 0);
        assert!(cache.try_get_info(0x2080, 0x2080_1228, &mut g_first, |_| None));
        assert_eq!(rd32(&g_first, 8), 0x7000);

        // Large-control caches: 0x2080_9064 (520 B) and all-zero 0x2081_0108 (1376 B).
        let mut clk_pub = [0u8; 520];
        wr32(&mut clk_pub, 4, 2);
        wr32(&mut clk_pub, 8, 1);
        wr32(&mut clk_pub, 24, 4);
        let k_pub = cache.pre_key(0x2080, 0x2080_9064, &clk_pub);
        assert!(k_pub.is_some());
        wr32(&mut clk_pub, 12, 0x0000_0001);
        wr32(&mut clk_pub, 28, 0x0000_0010);
        cache.store(0x2080, 0x2080_9064, k_pub, &clk_pub);

        let mut clk_pub_req = [0u8; 520];
        wr32(&mut clk_pub_req, 4, 2);
        wr32(&mut clk_pub_req, 8, 1);
        wr32(&mut clk_pub_req, 24, 4);
        assert!(cache.try_get(0x2080, 0x2080_9064, &mut clk_pub_req));
        assert_eq!(rd32(&clk_pub_req, 28), 0x0000_0010);

        let mut clk_pub_diff = [0u8; 520];
        wr32(&mut clk_pub_diff, 4, 1);
        wr32(&mut clk_pub_diff, 8, 8);
        assert!(!cache.try_get(0x2080, 0x2080_9064, &mut clk_pub_diff));

        let mut binapi = [0u8; 1376];
        let k_bin = cache.pre_key(0x2081, 0x2081_0108, &binapi);
        assert_eq!(k_bin, Some(0));
        binapi[0] = 1;
        wr32(&mut binapi, 0x84, 3);
        cache.store(0x2081, 0x2081_0108, k_bin, &binapi);

        let mut binapi_zero_req = [0u8; 1376];
        assert!(cache.try_get(0x2081, 0x2081_0108, &mut binapi_zero_req));
        assert_eq!(binapi_zero_req[0], 1);
        assert_eq!(rd32(&binapi_zero_req, 0x84), 3);

        let mut binapi_nz_req = [0u8; 1376];
        binapi_nz_req[10] = 0x55;
        assert!(cache.pre_key(0x2081, 0x2081_0108, &binapi_nz_req).is_none());
        assert!(!cache.try_get(0x2081, 0x2081_0108, &mut binapi_nz_req));

        // 0x2080_014b keyed InfoROM object version + 0x0080_028e/0294 whole device caps.
        let mut irom = [b'O', b'E', b'M', 0, 0];
        let k_irom = cache.pre_key(0x2080, 0x2080_014b, &irom);
        irom[3] = 2;
        irom[4] = 1;
        cache.store(0x2080, 0x2080_014b, k_irom, &irom);
        let mut irom_req = [b'O', b'E', b'M', 0, 0];
        assert!(cache.try_get(0x2080, 0x2080_014b, &mut irom_req));
        assert_eq!((irom_req[3], irom_req[4]), (2, 1));
        let mut irom_miss = [b'E', b'C', b'C', 0, 0];
        assert!(!cache.try_get(0x2080, 0x2080_014b, &mut irom_miss));

        let vgx = [1u8; 1];
        cache.store(0x0080, 0x0080_028e, None, &vgx);
        let mut vgx_out = [0u8; 1];
        assert!(cache.try_get(0x0080, 0x0080_028e, &mut vgx_out));
        assert_eq!(vgx_out[0], 1);

        let mut brand = [0u8; 4];
        wr32(&mut brand, 0, 0x42);
        cache.store(0x0080, 0x0080_0294, None, &brand);
        let mut brand_out = [0u8; 4];
        assert!(cache.try_get(0x0080, 0x0080_0294, &mut brand_out));
        assert_eq!(rd32(&brand_out, 0), 0x42);

        // 0x2080_8159 (BYTE_TABLE, 332 B) info cache + 0x2080_8162 (PREDICATE, 1 B) whole cache.
        let mut bt = [0u8; 332];
        wr32(&mut bt, 0, 2);
        wr32(&mut bt, 4, 0x03);
        wr32(&mut bt, 8, 0x1111_2222);
        wr32(&mut bt, 12, 0x28);
        wr32(&mut bt, 16, 0x3333_4444);
        cache.store_info(0x2080, 0x2080_8159, &bt);

        let mut bt_req = [0u8; 332];
        wr32(&mut bt_req, 0, 1);
        wr32(&mut bt_req, 4, 0x28);
        assert!(cache.try_get_info(0x2080, 0x2080_8159, &mut bt_req, |_| None));
        assert_eq!(rd32(&bt_req, 8), 0x3333_4444);

        let mut bt_miss = [0u8; 332];
        wr32(&mut bt_miss, 0, 1);
        wr32(&mut bt_miss, 4, 0x29);
        assert!(!cache.try_get_info(0x2080, 0x2080_8159, &mut bt_miss, |_| None));

        cache.store(0x2080, 0x2080_8162, None, &[1]);
        let mut pred_out = [0u8; 1];
        assert!(cache.try_get(0x2080, 0x2080_8162, &mut pred_out));
        assert_eq!(pred_out[0], 1);

        // GR_GET_INFO_V2 (0x2080_1228) on 488-byte R580 layout: 58 entries hit, 59 entries must
        // not overwrite trailing 16-byte grRouteInfo (+472..+488) on lookup or insertion.
        let mut gr_580 = [0u8; 488];
        wr32(&mut gr_580, 0, 58);
        for i in 0..58u32 {
            wr32(&mut gr_580, 4 + (i as usize) * 8, i);
            wr32(&mut gr_580, 8 + (i as usize) * 8, 0x5000 + i);
        }
        cache.store_info(0x2080, 0x2080_1228, &gr_580);
        let mut gr_580_hit = [0u8; 488];
        wr32(&mut gr_580_hit, 0, 58);
        for i in 0..58u32 {
            wr32(&mut gr_580_hit, 4 + (i as usize) * 8, i);
        }
        assert!(cache.try_get_info(0x2080, 0x2080_1228, &mut gr_580_hit, |_| None));
        assert_eq!(rd32(&gr_580_hit, 8 + 57 * 8), 0x5039);

        let mut gr_580_overflow = [0u8; 488];
        wr32(&mut gr_580_overflow, 0, 59);
        for i in 0..59u32 {
            wr32(&mut gr_580_overflow, 4 + (i as usize) * 8, i % 58);
        }
        wr32(&mut gr_580_overflow, 472, 0x1234_5678);
        assert!(!cache.try_get_info(0x2080, 0x2080_1228, &mut gr_580_overflow, |_| None));
        assert_eq!(rd32(&gr_580_overflow, 472), 0x1234_5678);

        // try_get_info calls host_value once per entry and preserves valid 0 results.
        let mut calls = 0u32;
        let mut single = [0u8; 20];
        wr32(&mut single, 0, 2);
        wr32(&mut single, 4, 0x09);
        wr32(&mut single, 12, 0x12);
        assert!(cache.try_get_info(0x2080, 0x2080_1303, &mut single, |idx| {
            calls += 1;
            if calls <= 2 {
                Some(if idx == 0x09 { 0 } else { 7 })
            } else {
                None
            }
        }));
        assert_eq!(calls, 2);
        assert_eq!(rd32(&single, 8), 0);
        assert_eq!(rd32(&single, 16), 7);

        // Device class (0x0080) must never hit or populate 0x2080_0102 info cache/host fast-path.
        let mut dev_info = [0u8; 12];
        wr32(&mut dev_info, 0, 1);
        wr32(&mut dev_info, 4, 0x3d);
        wr32(&mut dev_info, 8, 99);
        cache.store_info(0x0080, 0x2080_0102, &dev_info);
        wr32(&mut dev_info, 8, 0);
        assert!(!cache.try_get_info(0x0080, 0x2080_0102, &mut dev_info, |_| Some(1)));
        assert_eq!(rd32(&dev_info, 8), 0);
        assert!(cache.try_get_info(0x2080, 0x2080_0102, &mut dev_info, |_| Some(1)));
        assert_eq!(rd32(&dev_info, 8), 1);
    }

    #[test]
    fn o4_caps_populated_roundtrip_and_static_controls() {
        let mut cache = Box::new(RmCtrlCache::default());

        // 1. Fixed store-drop bug: 0x0080_1109 and 0x2080_1227 have bCapsPopulated == 0 on
        //    input and GSP-RM sets bCapsPopulated = 1 on output.
        for &(class, cmd) in &[(0x0080u32, 0x0080_1109u32), (0x2080u32, 0x2080_1227u32)] {
            let mut req = [0u8; 44];
            let pre = cache.pre_key(class, cmd, &req);
            assert!(
                pre.is_some(),
                "cmd 0x{cmd:x} pre_key should accept zero bCapsPopulated"
            );
            // Simulate GSP-RM setting caps bytes (capsTbl[0..23]) and bCapsPopulated = 1
            // while keeping grRouteInfo[24..40] all-zero.
            req[0] = 0xab;
            req[22] = 0xcd;
            req[40] = 1;
            cache.store(class, cmd, pre, &req);

            // Second request with bCapsPopulated == 0 must HIT and receive populated reply.
            let mut hit = [0u8; 44];
            assert!(cache.try_get(class, cmd, &mut hit));
            assert_eq!(hit[0], 0xab);
            assert_eq!(hit[22], 0xcd);
            assert_eq!(hit[40], 1);

            // Request that ALREADY sets bCapsPopulated == 1 must NOT hit or store.
            let mut already = [0u8; 44];
            already[40] = 1;
            assert!(cache.pre_key(class, cmd, &already).is_none());
            assert!(!cache.try_get(class, cmd, &mut already));
        }

        // 2. 0x2080_a026 (PERF_GET_VIRTUAL_PSTATE_INFO, 532 B): keyed by index (offset 0),
        //    invalidated on 0x2080_e0af.
        let mut vp0 = [0u8; 532];
        wr32(&mut vp0, 0, 3); // virtualPstate = 3
        let k_vp = cache.pre_key(0x2080, 0x2080_a026, &vp0);
        assert!(k_vp.is_some());
        wr32(&mut vp0, 8, 2_100_000);
        cache.store(0x2080, 0x2080_a026, k_vp, &vp0);

        let mut vp_hit = [0u8; 532];
        wr32(&mut vp_hit, 0, 3);
        assert!(cache.try_get(0x2080, 0x2080_a026, &mut vp_hit));
        assert_eq!(rd32(&vp_hit, 8), 2_100_000);

        let mut vp_other = [0u8; 532];
        wr32(&mut vp_other, 0, 4);
        assert!(!cache.try_get(0x2080, 0x2080_a026, &mut vp_other));

        cache.invalidate_large(0x2080_a026);
        let mut vp_after = [0u8; 532];
        wr32(&mut vp_after, 0, 3);
        assert!(!cache.try_get(0x2080, 0x2080_a026, &mut vp_after));

        // 3. 0x2080_3002 (NVLINK_GET_NVLINK_STATUS, ~27.7 KiB): cached compactly ONLY when
        //    enabledLinkMask == 0 and all link entries are zero.
        let mut nvl_nz = vec![0u8; 27_720];
        wr32(&mut nvl_nz, 0, 1); // enabledLinkMask = 1 (non-zero!)
        let k_nz = cache.pre_key(0x2080, 0x2080_3002, &nvl_nz);
        assert!(k_nz.is_none()); // non-zero input rejected
        let mut nvl_reply_nz = vec![0u8; 27_720];
        let k_z = cache.pre_key(0x2080, 0x2080_3002, &nvl_reply_nz);
        assert!(k_z.is_some());
        wr32(&mut nvl_reply_nz, 0, 1); // reply has active link!
        cache.store(0x2080, 0x2080_3002, k_z, &nvl_reply_nz);
        let mut nvl_probe = vec![0u8; 27_720];
        assert!(!cache.try_get(0x2080, 0x2080_3002, &mut nvl_probe));

        // Zero-link reply with caps header bytes IS cached and replayed cleanly.
        let mut nvl_zero = vec![0u8; 27_720];
        let k_z2 = cache.pre_key(0x2080, 0x2080_3002, &nvl_zero);
        assert!(k_z2.is_some());
        wr32(&mut nvl_zero, 4, 0x0000_0001); // caps header field
        cache.store(0x2080, 0x2080_3002, k_z2, &nvl_zero);
        let mut nvl_hit = vec![0u8; 27_720];
        assert!(cache.try_get(0x2080, 0x2080_3002, &mut nvl_hit));
        assert_eq!(rd32(&nvl_hit, 0), 0);
        assert_eq!(rd32(&nvl_hit, 4), 0x0000_0001);

        // 4. Before MIG state is confirmed (`0x2080_0102` index `0x2a`), MIG-sensitive
        //    `0x2080_3801` and FB indices (`0x0a`/`0x11`/`0x15`/`0x1e`) must stay ineligible.
        let mut fs = vec![0u8; 1928];
        wr32(&mut fs, 0, 1); // numQueries = 1
        wr32(&mut fs, 8, 1); // queryType = 1 (TPC_MASK, static)
        assert!(cache.pre_key(0x2080, 0x2080_3801, &fs).is_none());
        let mut fb_mig = [0u8; 12];
        wr32(&mut fb_mig, 0, 1);
        wr32(&mut fb_mig, 4, 0x0a); // MAPPABLE_HEAP_SIZE
        wr32(&mut fb_mig, 8, 0x1234);
        cache.store_info(0x2080, 0x2080_1303, &fb_mig);
        let mut fb_mig_req = [0u8; 12];
        wr32(&mut fb_mig_req, 0, 1);
        wr32(&mut fb_mig_req, 4, 0x0a);
        assert!(!cache.try_get_info(0x2080, 0x2080_1303, &mut fb_mig_req, |_| None));

        // 5. 0x2080_0102 index 0x2a (GPU_SMC_MODE): cached ONLY when value == 0 (UNSUPPORTED),
        //    and confirms MIG is disabled so MIG-sensitive entries become cacheable.
        let mut smc0 = [0u8; 12];
        wr32(&mut smc0, 0, 1);
        wr32(&mut smc0, 4, 0x2a);
        wr32(&mut smc0, 8, 0); // UNSUPPORTED
        cache.store_info(0x2080, 0x2080_0102, &smc0);
        let mut smc_req = [0u8; 12];
        wr32(&mut smc_req, 0, 1);
        wr32(&mut smc_req, 4, 0x2a);
        assert!(cache.try_get_info(0x2080, 0x2080_0102, &mut smc_req, |_| None));
        assert_eq!(rd32(&smc_req, 8), 0);

        // Now 0x2080_3801 (GRMGR_GET_GR_FS_INFO, 1928 B) caches static non-SMC queries,
        // rejects SMC queries, and invalidates when MIG becomes active.
        let k_fs = cache.pre_key(0x2080, 0x2080_3801, &fs);
        assert!(k_fs.is_some());
        wr32(&mut fs, 16, 0x00ff_ffff);
        cache.store(0x2080, 0x2080_3801, k_fs, &fs);

        let mut fs_hit = vec![0u8; 1928];
        wr32(&mut fs_hit, 0, 1);
        wr32(&mut fs_hit, 8, 1);
        assert!(cache.try_get(0x2080, 0x2080_3801, &mut fs_hit));
        assert_eq!(rd32(&fs_hit, 16), 0x00ff_ffff);

        // SMC/MIG query type (e.g. 9 = CHIPLET_GPC_MAP) is rejected.
        let mut fs_smc = vec![0u8; 1928];
        wr32(&mut fs_smc, 0, 1);
        wr32(&mut fs_smc, 8, 9);
        assert!(cache.pre_key(0x2080, 0x2080_3801, &fs_smc).is_none());

        // 6. 0x2080_012f (QUERY_ECC_STATUS, 1824 B): cached ONLY when all units disabled.
        let mut ecc_on = vec![0u8; 1824];
        let k_ecc = cache.pre_key(0x2080, 0x2080_012f, &ecc_on);
        assert!(k_ecc.is_some());
        ecc_on[0] = 1; // units[0].enabled = 1
        cache.store(0x2080, 0x2080_012f, k_ecc, &ecc_on);
        let mut ecc_probe = vec![0u8; 1824];
        assert!(!cache.try_get(0x2080, 0x2080_012f, &mut ecc_probe));

        let mut ecc_off = vec![0u8; 1824];
        let k_ecc2 = cache.pre_key(0x2080, 0x2080_012f, &ecc_off);
        ecc_off[2] = 1; // units[0].supported = 1, enabled = 0
        ecc_off[3] = 0x5a; // unit padding byte must be scrubbed on store
        ecc_off[1824 - 22] = 0xa5; // tail padding byte must be scrubbed on store
        cache.store(0x2080, 0x2080_012f, k_ecc2, &ecc_off);
        let mut ecc_hit = vec![0u8; 1824];
        assert!(cache.try_get(0x2080, 0x2080_012f, &mut ecc_hit));
        assert_eq!(ecc_hit[2], 1);
        assert_eq!(ecc_hit[3], 0);
        assert_eq!(ecc_hit[1824 - 22], 0);

        // Non-zero trailing/padding input bytes on 0x2080_3801 / 0x2080_a026 / 0x2080_012f miss.
        let mut fs_dirty_tail = vec![0u8; 1928];
        wr32(&mut fs_dirty_tail, 0, 1);
        wr32(&mut fs_dirty_tail, 8, 1);
        fs_dirty_tail[8 + 20] = 0x77; // unused queries[1] byte
        assert!(cache.pre_key(0x2080, 0x2080_3801, &fs_dirty_tail).is_none());
        let mut vp_dirty_tail = [0u8; 532];
        wr32(&mut vp_dirty_tail, 0, 3);
        vp_dirty_tail[531] = 0x33; // unused clk[] tail byte
        assert!(cache.pre_key(0x2080, 0x2080_a026, &vp_dirty_tail).is_none());
        let mut ecc_dirty_in = vec![0u8; 1824];
        ecc_dirty_in[5] = 0x11; // non-zero padding in input
        assert!(cache.pre_key(0x2080, 0x2080_012f, &ecc_dirty_in).is_none());

        // MIG-sensitive FB_GET_INFO_V2 indices (0x0a, 0x11, 0x15, 0x1e) cache once MIG is
        // confirmed off, and are evicted/blocked once MIG activates.
        cache.store_info(0x2080, 0x2080_1303, &fb_mig);
        assert!(cache.try_get_info(0x2080, 0x2080_1303, &mut fb_mig_req, |_| None));
        assert_eq!(rd32(&fb_mig_req, 8), 0x1234);

        // Enabling MIG invalidates 0x2080_3801 and MIG-sensitive FB indices (0x0a/0x11/0x15/0x1e).
        let mut smc1 = [0u8; 12];
        wr32(&mut smc1, 0, 1);
        wr32(&mut smc1, 4, 0x2a);
        wr32(&mut smc1, 8, 1); // ENABLED
        cache.store_info(0x2080, 0x2080_0102, &smc1);
        let mut fs_after_mig = vec![0u8; 1928];
        wr32(&mut fs_after_mig, 0, 1);
        wr32(&mut fs_after_mig, 8, 1);
        assert!(!cache.try_get(0x2080, 0x2080_3801, &mut fs_after_mig));
        assert!(cache.pre_key(0x2080, 0x2080_3801, &fs_after_mig).is_none());
        let mut fb_mig_after = [0u8; 12];
        wr32(&mut fb_mig_after, 0, 1);
        wr32(&mut fb_mig_after, 4, 0x0a);
        assert!(!cache.try_get_info(0x2080, 0x2080_1303, &mut fb_mig_after, |_| None));
        cache.store_info(0x2080, 0x2080_1303, &fb_mig);
        assert!(!cache.try_get_info(0x2080, 0x2080_1303, &mut fb_mig_after, |_| None));

        // 7. Dynamic controls (0x2080_200a PERF_BOOST, dynamic info indices) are NEVER cached.
        let boost = [0u8; 32];
        assert!(cache.pre_key(0x2080, 0x2080_200a, &boost).is_none());
        let mut dyn_bus = [0u8; 12];
        wr32(&mut dyn_bus, 0, 1);
        wr32(&mut dyn_bus, 4, 0x14); // PCIE_GEN_INFO (dynamic)
        wr32(&mut dyn_bus, 8, 4);
        cache.store_info(0x2080, 0x2080_1823, &dyn_bus);
        let mut dyn_req = [0u8; 12];
        wr32(&mut dyn_req, 0, 1);
        wr32(&mut dyn_req, 4, 0x14);
        assert!(!cache.try_get_info(0x2080, 0x2080_1823, &mut dyn_req, |_| None));

        // New static 0x2080_1303 / 0x2080_1823 / 0x2080_0102 indices ARE cached.
        let mut fb_static = [0u8; 12];
        wr32(&mut fb_static, 0, 1);
        wr32(&mut fb_static, 4, 0x06); // BUS_WIDTH (static, non-MIG-sensitive)
        wr32(&mut fb_static, 8, 384);
        cache.store_info(0x2080, 0x2080_1303, &fb_static);
        let mut fb_req = [0u8; 12];
        wr32(&mut fb_req, 0, 1);
        wr32(&mut fb_req, 4, 0x06);
        assert!(cache.try_get_info(0x2080, 0x2080_1303, &mut fb_req, |_| None));
        assert_eq!(rd32(&fb_req, 8), 384);
    }

    #[test]
    fn mig_unknown_gates_sensitive_fb_and_fs_and_includes_0x04_and_0x15() {
        let mut cache = Box::new(RmCtrlCache::default());

        // Before MIG state is known, all MIG-sensitive FB indices
        // (0x04 PARTITION_COUNT, 0x0a, 0x11, 0x15, 0x1e) and 0x2080_3801 must neither
        // store nor hit, while non-MIG-sensitive FB indices work.
        for &idx in &[0x04u32, 0x0a, 0x11, 0x15, 0x1e] {
            let mut reply = [0u8; 12];
            wr32(&mut reply, 0, 1);
            wr32(&mut reply, 4, idx);
            wr32(&mut reply, 8, 0x1000 + idx);
            cache.store_info(0x2080, 0x2080_1303, &reply);
            let mut req = [0u8; 12];
            wr32(&mut req, 0, 1);
            wr32(&mut req, 4, idx);
            assert!(
                !cache.try_get_info(0x2080, 0x2080_1303, &mut req, |_| None),
                "FB index {idx:#x} must not hit before MIG state is known"
            );
        }

        let mut static_fb = [0u8; 12];
        wr32(&mut static_fb, 0, 1);
        wr32(&mut static_fb, 4, 0x06); // BUS_WIDTH (not MIG-sensitive)
        wr32(&mut static_fb, 8, 384);
        cache.store_info(0x2080, 0x2080_1303, &static_fb);
        let mut static_req = [0u8; 12];
        wr32(&mut static_req, 0, 1);
        wr32(&mut static_req, 4, 0x06);
        assert!(cache.try_get_info(0x2080, 0x2080_1303, &mut static_req, |_| None));
        assert_eq!(rd32(&static_req, 8), 384);

        // Observing 0x2080_0102 index 0x2a == 2 (DISABLED) confirms MIG is off without caching
        // 0x2a itself, unlocking 0x04/0x0a/0x11/0x15/0x1e and 0x2080_3801.
        let mut smc_disabled = [0u8; 12];
        wr32(&mut smc_disabled, 0, 1);
        wr32(&mut smc_disabled, 4, 0x2a);
        wr32(&mut smc_disabled, 8, 2); // DISABLED
        cache.store_info(0x2080, 0x2080_0102, &smc_disabled);
        let mut smc_probe = [0u8; 12];
        wr32(&mut smc_probe, 0, 1);
        wr32(&mut smc_probe, 4, 0x2a);
        assert!(!cache.try_get_info(0x2080, 0x2080_0102, &mut smc_probe, |_| None));

        for &idx in &[0x04u32, 0x0a, 0x11, 0x15, 0x1e] {
            let mut reply = [0u8; 12];
            wr32(&mut reply, 0, 1);
            wr32(&mut reply, 4, idx);
            wr32(&mut reply, 8, 0x2000 + idx);
            cache.store_info(0x2080, 0x2080_1303, &reply);
            let mut req = [0u8; 12];
            wr32(&mut req, 0, 1);
            wr32(&mut req, 4, idx);
            assert!(
                cache.try_get_info(0x2080, 0x2080_1303, &mut req, |_| None),
                "FB index {idx:#x} should hit once MIG is confirmed disabled"
            );
            assert_eq!(rd32(&req, 8), 0x2000 + idx);
        }

        // Enabling MIG evicts all five MIG-sensitive indices (including 0x04 PARTITION_COUNT and
        // 0x15), and a later DISABLED observation cannot clear the latched Active state.
        cache.note_mig_active();
        cache.store_info(0x2080, 0x2080_0102, &smc_disabled);
        for &idx in &[0x04u32, 0x0a, 0x11, 0x15, 0x1e] {
            let mut req = [0u8; 12];
            wr32(&mut req, 0, 1);
            wr32(&mut req, 4, idx);
            assert!(
                !cache.try_get_info(0x2080, 0x2080_1303, &mut req, |_| None),
                "FB index {idx:#x} must stay evicted after MIG activation"
            );
        }
    }
}
