//! Clean-room `#![no_std]` NVKMS 580.178.04 stateful display backend:
//! - Permissions (`GRANT` / `ACQUIRE` / `REVOKE_PERMISSIONS`, cmds 40–42)
//! - Deferred Request FIFOs (`REGISTER` / `UNREGISTER_DEFERRED_REQUEST_FIFO`, cmds 44–45)
//! - Swap-Group lifecycle, membership, clip list & cross-fd sharing (cmds 46–53)
//! - Dpy & Disp Attributes (`SET` / `GET` / `GET_VALID_VALUES`, cmds 22–27)
//! - Vblank Sync Objects & Semaphore Controls, Fliplock, Mux & Cmd 63/64 (cmds 54–64)
//! - Per-file Event Queue & Unicast Event State (cmds 32–34)

use super::{EBUSY, EINVAL, ENOSPC, EOPNOTSUPP, EPERM, MAX_HEADS_PER_DISP, MAX_RM_DEVICES};

/// Stock 580.178.04 `NvKmsPermissionsType` values (`nvkms-api.h` / `nvidia-drm-ioctl.h`):
/// `1 = FLIPPING`, `2 = MODESET`, `3 = SUB_OWNER`.
pub const PERM_TYPE_FLIPPING: u32 = 1;
pub const PERM_TYPE_MODESET: u32 = 2;
pub const PERM_TYPE_SUB_OWNERSHIP: u32 = 3;
/// Valid bitmask in `REVOKE_PERMISSIONS` (`(1<<1)|(1<<2)|(1<<3) = 0x0e`, verified from `_nv000747kms`).
pub const PERM_REVOKE_VALID_MASK: u32 = (1 << 1) | (1 << 2) | (1 << 3);

pub const MAX_PERM_GRANTS: usize = 32;
pub const MAX_PERM_ACQUIRES: usize = 64;
pub const MAX_DEFERRED_FIFOS: usize = 64;
pub const MAX_SWAP_GROUPS: usize = 32;
pub const MAX_SWAP_GROUP_GRANTS: usize = 32;
pub const MAX_SWAP_GROUP_ACQUIRES: usize = 64;
pub const MAX_SWAP_GROUP_MEMBERS: usize = 64;
pub const MAX_VBLANK_SYNC_OBJS: usize = 32;
pub const MAX_VBLANK_SEM_CTRLS: usize = 32;
pub const MAX_DPY_ATTR_ID: u32 = 34; // 0x22 verified from `_nv002969kms`
pub const MAX_DISP_ATTR_ID: u32 = 8;
pub const MAX_EVENTS_PER_QUEUE: usize = 16;

/// Valid NVKMS event interest bitmask (`bits 0..=5`, matching `enum NvKmsEventType`).
pub const NVKMS_EVENT_INTEREST_VALID_MASK: u32 = 0x3f;

// =========================================================================
// Permissions Registry (cmds 40, 41, 42 + DRM GRANT/REVOKE_PERMISSIONS)
// =========================================================================

/// Exact size of the 580.178.04 `NvKmsPermissions` union payload following the `type` u32
/// (`sizeof(NvKmsPermissions) = 132 = 4 + 128`).
pub const PERM_PAYLOAD_BYTES: usize = 128;

fn payload_is_zero(p: &[u8; PERM_PAYLOAD_BYTES]) -> bool {
    let mut acc = 0u8;
    let mut i = 0;
    while i < PERM_PAYLOAD_BYTES {
        acc |= p[i];
        i += 1;
    }
    acc == 0
}

fn copy_payload(dst: &mut [u8; PERM_PAYLOAD_BYTES], src: &[u8; PERM_PAYLOAD_BYTES]) {
    let mut i = 0;
    while i < PERM_PAYLOAD_BYTES {
        dst[i] = core::hint::black_box(src[i]);
        i += 1;
    }
}

fn subtract_payload(dst: &mut [u8; PERM_PAYLOAD_BYTES], mask: &[u8; PERM_PAYLOAD_BYTES]) -> bool {
    let mut rem = 0u8;
    let mut i = 0;
    while i < PERM_PAYLOAD_BYTES {
        let v = dst[i] & !mask[i];
        dst[i] = v;
        rem |= v;
        i += 1;
    }
    rem == 0
}

#[derive(Debug, Clone, Copy)]
struct PermGrantEntry {
    in_use: bool,
    /// True while an `acquire()` has copied out this grant and is waiting for
    /// userspace reply copyout to commit or roll back; keeps the slot reserved.
    pending_commit: bool,
    /// Unique token binding this reservation to the single in-flight acquire call.
    pending_token: u64,
    grant_file_id: u64,
    owner_file_id: u64,
    owner_device_handle: u32,
    rm_device_id: u32,
    perm_type: u32,
    payload: [u8; PERM_PAYLOAD_BYTES],
}

#[derive(Debug, Clone, Copy)]
struct PermAcquireEntry {
    in_use: bool,
    /// True until `commit_acquire` runs after userspace reply copyout succeeds;
    /// keeps tentative authority hidden from `has_permission` and uniquely identifies
    /// the in-flight acquisition for commit/rollback.
    pending_commit: bool,
    /// Unique token matching the reserved grant row for this in-flight acquire call.
    pending_token: u64,
    acquirer_file_id: u64,
    acquirer_device_handle: u32,
    owner_file_id: u64,
    owner_device_handle: u32,
    grant_file_id: u64,
    rm_device_id: u32,
    perm_type: u32,
    payload: [u8; PERM_PAYLOAD_BYTES],
}

pub struct PermissionTable {
    next_pending_token: u64,
    grants: [PermGrantEntry; MAX_PERM_GRANTS],
    acquires: [PermAcquireEntry; MAX_PERM_ACQUIRES],
}

impl Default for PermissionTable {
    fn default() -> Self {
        Self::new()
    }
}

impl PermissionTable {
    pub const fn new() -> Self {
        Self {
            next_pending_token: 1,
            grants: [PermGrantEntry {
                in_use: false,
                pending_commit: false,
                pending_token: 0,
                grant_file_id: 0,
                owner_file_id: 0,
                owner_device_handle: 0,
                rm_device_id: 0,
                perm_type: 0,
                payload: [0u8; PERM_PAYLOAD_BYTES],
            }; MAX_PERM_GRANTS],
            acquires: [PermAcquireEntry {
                in_use: false,
                pending_commit: false,
                pending_token: 0,
                acquirer_file_id: 0,
                acquirer_device_handle: 0,
                owner_file_id: 0,
                owner_device_handle: 0,
                grant_file_id: 0,
                rm_device_id: 0,
                perm_type: 0,
                payload: [0u8; PERM_PAYLOAD_BYTES],
            }; MAX_PERM_ACQUIRES],
        }
    }

    fn alloc_pending_token(&mut self) -> u64 {
        let tok = self.next_pending_token;
        self.next_pending_token = self.next_pending_token.wrapping_add(1);
        if self.next_pending_token == 0 {
            self.next_pending_token = 1;
        }
        tok
    }

    pub fn grant(
        &mut self,
        owner_file_id: u64,
        owner_device_handle: u32,
        rm_device_id: u32,
        grant_file_id: u64,
        perm_type: u32,
        payload: &[u8; PERM_PAYLOAD_BYTES],
    ) -> Result<(), i32> {
        if owner_file_id == 0
            || owner_device_handle == 0
            || rm_device_id >= MAX_RM_DEVICES
            || grant_file_id == 0
            || grant_file_id == owner_file_id
        {
            return Err(EINVAL);
        }
        if !(PERM_TYPE_FLIPPING..=PERM_TYPE_SUB_OWNERSHIP).contains(&perm_type) {
            return Err(EINVAL);
        }
        let mut free_idx = None;
        for (idx, g) in self.grants.iter().enumerate() {
            if g.in_use && g.grant_file_id == grant_file_id {
                return Err(EINVAL);
            }
            if !g.in_use && free_idx.is_none() {
                free_idx = Some(idx);
            }
        }
        let idx = free_idx.ok_or(ENOSPC)?;
        let g = &mut self.grants[idx];
        g.in_use = true;
        g.pending_commit = false;
        g.pending_token = 0;
        g.grant_file_id = grant_file_id;
        g.owner_file_id = owner_file_id;
        g.owner_device_handle = owner_device_handle;
        g.rm_device_id = rm_device_id;
        g.perm_type = perm_type;
        copy_payload(&mut g.payload, payload);
        Ok(())
    }

    pub fn grant_rm_device(&self, grant_file_id: u64) -> Result<u32, i32> {
        if grant_file_id == 0 {
            return Err(EINVAL);
        }
        for g in &self.grants {
            if g.in_use && !g.pending_commit && g.grant_file_id == grant_file_id {
                return Ok(g.rm_device_id);
            }
        }
        Err(EINVAL)
    }

    pub fn acquire(
        &mut self,
        acquirer_file_id: u64,
        acquirer_device_handle: u32,
        acquirer_rm_device_id: u32,
        grant_file_id: u64,
        out_payload: &mut [u8; PERM_PAYLOAD_BYTES],
    ) -> Result<(u32, u64), i32> {
        if acquirer_file_id == 0 || acquirer_device_handle == 0 || grant_file_id == 0 {
            return Err(EINVAL);
        }
        let mut grant_idx = None;
        for (idx, g) in self.grants.iter().enumerate() {
            if g.in_use && !g.pending_commit && g.grant_file_id == grant_file_id {
                if g.rm_device_id != acquirer_rm_device_id {
                    return Err(EINVAL);
                }
                grant_idx = Some(idx);
                break;
            }
        }
        let gi = grant_idx.ok_or(EINVAL)?;

        let mut free_idx = None;
        for (idx, a) in self.acquires.iter().enumerate() {
            if !a.in_use && free_idx.is_none() {
                free_idx = Some(idx);
            }
        }
        let ai = free_idx.ok_or(ENOSPC)?;
        let tok = self.alloc_pending_token();
        let g = &mut self.grants[gi];
        let a = &mut self.acquires[ai];
        a.in_use = true;
        a.pending_commit = true;
        a.pending_token = tok;
        a.acquirer_file_id = acquirer_file_id;
        a.acquirer_device_handle = acquirer_device_handle;
        a.owner_file_id = g.owner_file_id;
        a.owner_device_handle = g.owner_device_handle;
        a.grant_file_id = g.grant_file_id;
        a.rm_device_id = g.rm_device_id;
        a.perm_type = g.perm_type;
        copy_payload(&mut a.payload, &g.payload);
        copy_payload(out_payload, &g.payload);
        // Reserve the grant slot until reply copyout commits or rolls back.
        g.pending_commit = true;
        g.pending_token = tok;
        Ok((g.perm_type, tok))
    }

    /// Finalizes `ACQUIRE_PERMISSIONS` after reply copyout succeeds: publishes ONLY the
    /// tentative acquired permission row matching `(grant_file_id, pending_token)` and
    /// consumes the reserved one-shot grant slot only when that acquisition is still live
    /// (if a concurrent `FREE_DEVICE` already removed the tentative row, un-reserve instead).
    pub fn commit_acquire(&mut self, grant_file_id: u64, pending_token: u64) {
        let mut found_acq = false;
        for a in &mut self.acquires {
            if a.in_use
                && a.pending_commit
                && a.grant_file_id == grant_file_id
                && a.pending_token == pending_token
            {
                a.pending_commit = false;
                a.pending_token = 0;
                found_acq = true;
                break;
            }
        }
        for g in &mut self.grants {
            if g.in_use
                && g.pending_commit
                && g.grant_file_id == grant_file_id
                && g.pending_token == pending_token
            {
                if found_acq {
                    g.in_use = false;
                }
                g.pending_commit = false;
                g.pending_token = 0;
                break;
            }
        }
    }

    /// Transactional rollback for `ACQUIRE_PERMISSIONS` if reply copyout faults:
    /// removes ONLY the tentative acquired row matching `pending_token` and un-reserves
    /// ONLY its matching grant slot (never touching newer acquisitions or revoked rights).
    pub fn rollback_acquire(
        &mut self,
        acquirer_file_id: u64,
        acquirer_device_handle: u32,
        grant_file_id: u64,
        pending_token: u64,
    ) {
        for a in &mut self.acquires {
            if a.in_use
                && a.pending_commit
                && a.pending_token == pending_token
                && a.acquirer_file_id == acquirer_file_id
                && a.acquirer_device_handle == acquirer_device_handle
                && a.grant_file_id == grant_file_id
            {
                a.in_use = false;
                a.pending_commit = false;
                a.pending_token = 0;
                break;
            }
        }
        for g in &mut self.grants {
            if g.in_use
                && g.pending_commit
                && g.grant_file_id == grant_file_id
                && g.pending_token == pending_token
            {
                g.pending_commit = false;
                g.pending_token = 0;
                break;
            }
        }
    }

    /// Selective revocation for `REVOKE_PERMISSIONS` when `typeMask == 0` (explicit
    /// `NvKmsPermissions` record matching stock 580 `RevokePermissionsSet`):
    /// only FLIPPING (1) and MODESET (2) are accepted for explicit subtraction;
    /// SUB_OWNER (3) is rejected with `EINVAL` without mutating state.
    pub fn revoke_explicit(
        &mut self,
        owner_file_id: u64,
        rm_device_id: u32,
        perm_type: u32,
        revoke_payload: &[u8; PERM_PAYLOAD_BYTES],
    ) -> Result<(), i32> {
        if owner_file_id == 0
            || rm_device_id >= MAX_RM_DEVICES
            || (perm_type != PERM_TYPE_FLIPPING && perm_type != PERM_TYPE_MODESET)
        {
            return Err(EINVAL);
        }
        if payload_is_zero(revoke_payload) {
            return Ok(());
        }
        // Apply subtraction to both open and pending_commit reserved grants so rollback
        // cannot restore explicitly revoked rights.
        for g in &mut self.grants {
            if g.in_use
                && g.owner_file_id == owner_file_id
                && g.rm_device_id == rm_device_id
                && g.perm_type == perm_type
                && subtract_payload(&mut g.payload, revoke_payload)
            {
                g.in_use = false;
                g.pending_commit = false;
            }
        }
        for a in &mut self.acquires {
            if a.in_use
                && a.owner_file_id == owner_file_id
                && a.rm_device_id == rm_device_id
                && a.perm_type == perm_type
                && subtract_payload(&mut a.payload, revoke_payload)
            {
                a.in_use = false;
                a.pending_commit = false;
            }
        }
        Ok(())
    }

    pub fn revoke(
        &mut self,
        owner_file_id: u64,
        rm_device_id: u32,
        type_mask: u32,
        dpy_mask: u32,
    ) -> Result<(), i32> {
        if owner_file_id == 0 || rm_device_id >= MAX_RM_DEVICES {
            return Err(EINVAL);
        }
        if type_mask == 0 || (type_mask & !PERM_REVOKE_VALID_MASK) != 0 {
            return Err(EINVAL);
        }
        let mut dpy_sub = [0u8; PERM_PAYLOAD_BYTES];
        if dpy_mask != 0 {
            let b = dpy_mask.to_le_bytes();
            dpy_sub[0] = b[0];
            dpy_sub[1] = b[1];
            dpy_sub[2] = b[2];
            dpy_sub[3] = b[3];
        }
        for g in &mut self.grants {
            if g.in_use
                && g.owner_file_id == owner_file_id
                && g.rm_device_id == rm_device_id
                && ((type_mask & (1u32 << g.perm_type)) != 0)
            {
                if dpy_mask == 0 || subtract_payload(&mut g.payload, &dpy_sub) {
                    g.in_use = false;
                    g.pending_commit = false;
                }
            }
        }
        for a in &mut self.acquires {
            if a.in_use
                && a.owner_file_id == owner_file_id
                && a.rm_device_id == rm_device_id
                && ((type_mask & (1u32 << a.perm_type)) != 0)
            {
                if dpy_mask == 0 || subtract_payload(&mut a.payload, &dpy_sub) {
                    a.in_use = false;
                    a.pending_commit = false;
                }
            }
        }
        Ok(())
    }

    pub fn has_permission(&self, file_id: u64, rm_device_id: u32, perm_type: u32) -> bool {
        for a in &self.acquires {
            if a.in_use
                && !a.pending_commit
                && a.acquirer_file_id == file_id
                && a.rm_device_id == rm_device_id
                && a.perm_type == perm_type
            {
                return true;
            }
        }
        false
    }

    pub fn release_device(&mut self, file_id: u64, device_handle: u32) {
        for g in &mut self.grants {
            if g.in_use && g.owner_file_id == file_id && g.owner_device_handle == device_handle {
                g.in_use = false;
                g.pending_commit = false;
            }
        }
        for a in &mut self.acquires {
            if a.in_use
                && ((a.acquirer_file_id == file_id && a.acquirer_device_handle == device_handle)
                    || (a.owner_file_id == file_id && a.owner_device_handle == device_handle))
            {
                a.in_use = false;
                a.pending_commit = false;
            }
        }
    }

    pub fn release_file(&mut self, file_id: u64) {
        for g in &mut self.grants {
            if g.in_use && (g.owner_file_id == file_id || g.grant_file_id == file_id) {
                g.in_use = false;
                g.pending_commit = false;
            }
        }
        for a in &mut self.acquires {
            if a.in_use && (a.acquirer_file_id == file_id || a.owner_file_id == file_id) {
                a.in_use = false;
                a.pending_commit = false;
            }
        }
    }
}

// =========================================================================
// Deferred Request FIFO Registry (cmds 44, 45)
// =========================================================================

#[derive(Debug, Clone, Copy, Default)]
struct DeferredFifoEntry {
    in_use: bool,
    file_id: u64,
    device_handle: u32,
    surface_handle: u32,
    fifo_handle: u32,
}

pub struct DeferredFifoRegistry {
    entries: [DeferredFifoEntry; MAX_DEFERRED_FIFOS],
}

impl Default for DeferredFifoRegistry {
    fn default() -> Self {
        Self::new()
    }
}

impl DeferredFifoRegistry {
    pub const fn new() -> Self {
        Self {
            entries: [DeferredFifoEntry {
                in_use: false,
                file_id: 0,
                device_handle: 0,
                surface_handle: 0,
                fifo_handle: 0,
            }; MAX_DEFERRED_FIFOS],
        }
    }

    pub fn register(
        &mut self,
        file_id: u64,
        device_handle: u32,
        surface_handle: u32,
    ) -> Result<u32, i32> {
        if file_id == 0 || device_handle == 0 || surface_handle == 0 {
            return Err(EINVAL);
        }
        // No deferred-request FIFO consumer is wired yet; validate inputs and report
        // honest -EOPNOTSUPP without allocating an unusable handle.
        Err(EOPNOTSUPP)
    }

    pub fn unregister(
        &mut self,
        file_id: u64,
        device_handle: u32,
        fifo_handle: u32,
    ) -> Result<(), i32> {
        if file_id == 0 || device_handle == 0 || fifo_handle == 0 {
            return Err(EINVAL);
        }
        for e in &mut self.entries {
            if e.in_use
                && e.file_id == file_id
                && e.device_handle == device_handle
                && e.fifo_handle == fifo_handle
            {
                e.in_use = false;
                return Ok(());
            }
        }
        Err(EINVAL)
    }

    pub fn exists(&self, file_id: u64, device_handle: u32, fifo_handle: u32) -> bool {
        self.surface_for_fifo(file_id, device_handle, fifo_handle)
            .is_some()
    }

    pub fn surface_for_fifo(
        &self,
        file_id: u64,
        device_handle: u32,
        fifo_handle: u32,
    ) -> Option<u32> {
        for e in &self.entries {
            if e.in_use
                && e.file_id == file_id
                && e.device_handle == device_handle
                && e.fifo_handle == fifo_handle
            {
                return Some(e.surface_handle);
            }
        }
        None
    }

    pub fn release_device(&mut self, file_id: u64, device_handle: u32) {
        for e in &mut self.entries {
            if e.in_use && e.file_id == file_id && e.device_handle == device_handle {
                e.in_use = false;
            }
        }
    }

    pub fn release_file(&mut self, file_id: u64) {
        for e in &mut self.entries {
            if e.in_use && e.file_id == file_id {
                e.in_use = false;
            }
        }
    }
}

// =========================================================================
// Swap-Group Registry (cmds 46..=53)
// =========================================================================

#[derive(Debug, Clone, Copy, Default)]
struct SwapGroupEntry {
    in_use: bool,
    group_id: u32,
    owner_file_id: u64,
    owner_device_handle: u32,
    rm_device_id: u32,
    owner_handle: u32,
    head_mask_disp0: u32,
    clip_rects_count: u32,
}

#[derive(Debug, Clone, Copy, Default)]
struct SwapGroupGrantEntry {
    in_use: bool,
    pending_commit: bool,
    released_explicitly: bool,
    pending_token: u64,
    grant_file_id: u64,
    group_id: u32,
}

#[derive(Debug, Clone, Copy, Default)]
struct SwapGroupAcquireEntry {
    in_use: bool,
    pending_token: u64,
    acquirer_file_id: u64,
    acquirer_device_handle: u32,
    acquirer_handle: u32,
    group_id: u32,
}

#[derive(Debug, Clone, Copy, Default)]
struct SwapGroupMemberEntry {
    in_use: bool,
    group_id: u32,
    file_id: u64,
    device_handle: u32,
    handle: u32,
    member_id: u32,
}

pub struct SwapGroupRegistry {
    next_id: u32,
    next_handle: u32,
    next_pending_token: u64,
    groups: [SwapGroupEntry; MAX_SWAP_GROUPS],
    grants: [SwapGroupGrantEntry; MAX_SWAP_GROUP_GRANTS],
    acquires: [SwapGroupAcquireEntry; MAX_SWAP_GROUP_ACQUIRES],
    members: [SwapGroupMemberEntry; MAX_SWAP_GROUP_MEMBERS],
}

impl Default for SwapGroupRegistry {
    fn default() -> Self {
        Self::new()
    }
}

impl SwapGroupRegistry {
    pub const fn new() -> Self {
        Self {
            next_id: 1,
            next_handle: 1,
            next_pending_token: 1,
            groups: [SwapGroupEntry {
                in_use: false,
                group_id: 0,
                owner_file_id: 0,
                owner_device_handle: 0,
                rm_device_id: 0,
                owner_handle: 0,
                head_mask_disp0: 0,
                clip_rects_count: 0,
            }; MAX_SWAP_GROUPS],
            grants: [SwapGroupGrantEntry {
                in_use: false,
                pending_commit: false,
                released_explicitly: false,
                pending_token: 0,
                grant_file_id: 0,
                group_id: 0,
            }; MAX_SWAP_GROUP_GRANTS],
            acquires: [SwapGroupAcquireEntry {
                in_use: false,
                pending_token: 0,
                acquirer_file_id: 0,
                acquirer_device_handle: 0,
                acquirer_handle: 0,
                group_id: 0,
            }; MAX_SWAP_GROUP_ACQUIRES],
            members: [SwapGroupMemberEntry {
                in_use: false,
                group_id: 0,
                file_id: 0,
                device_handle: 0,
                handle: 0,
                member_id: 0,
            }; MAX_SWAP_GROUP_MEMBERS],
        }
    }

    fn alloc_pending_token(&mut self) -> u64 {
        let tok = self.next_pending_token;
        self.next_pending_token = self.next_pending_token.wrapping_add(1);
        if self.next_pending_token == 0 {
            self.next_pending_token = 1;
        }
        tok
    }

    fn alloc_handle(&mut self) -> u32 {
        let h = self.next_handle;
        self.next_handle = self.next_handle.wrapping_add(1);
        if self.next_handle == 0 {
            self.next_handle = 1;
        }
        h
    }

    fn find_group_id(&self, file_id: u64, device_handle: u32, handle: u32) -> Option<u32> {
        for g in &self.groups {
            if g.in_use
                && g.owner_file_id == file_id
                && g.owner_device_handle == device_handle
                && g.owner_handle == handle
            {
                return Some(g.group_id);
            }
        }
        for a in &self.acquires {
            if a.in_use
                && a.acquirer_file_id == file_id
                && a.acquirer_device_handle == device_handle
                && a.acquirer_handle == handle
            {
                return Some(a.group_id);
            }
        }
        None
    }

    pub fn alloc(
        &mut self,
        owner_file_id: u64,
        owner_device_handle: u32,
        rm_device_id: u32,
        head_masks: &[u32; 8],
        num_disps: u32,
        num_heads: u32,
    ) -> Result<u32, i32> {
        if owner_file_id == 0 || owner_device_handle == 0 || rm_device_id >= MAX_RM_DEVICES {
            return Err(EINVAL);
        }
        let valid_head_bits = if num_heads >= 32 {
            u32::MAX
        } else {
            (1u32 << num_heads).saturating_sub(1)
        };
        let mut i = 0;
        while i < 8 {
            if (i as u32) >= num_disps {
                if head_masks[i] != 0 {
                    return Err(EINVAL);
                }
            } else if (head_masks[i] & !valid_head_bits) != 0 {
                return Err(EINVAL);
            }
            i += 1;
        }
        let mut free_idx = None;
        for (idx, g) in self.groups.iter().enumerate() {
            if !g.in_use && free_idx.is_none() {
                free_idx = Some(idx);
            }
        }
        let idx = free_idx.ok_or(ENOSPC)?;
        let gid = self.next_id;
        self.next_id = self.next_id.wrapping_add(1);
        if self.next_id == 0 {
            self.next_id = 1;
        }
        let handle = self.alloc_handle();
        self.groups[idx] = SwapGroupEntry {
            in_use: true,
            group_id: gid,
            owner_file_id,
            owner_device_handle,
            rm_device_id,
            owner_handle: handle,
            head_mask_disp0: head_masks[0],
            clip_rects_count: 0,
        };
        Ok(handle)
    }

    pub fn free(&mut self, owner_file_id: u64, device_handle: u32, handle: u32) -> Result<(), i32> {
        let mut target_gid = None;
        for g in &mut self.groups {
            if g.in_use
                && g.owner_file_id == owner_file_id
                && g.owner_device_handle == device_handle
                && g.owner_handle == handle
            {
                target_gid = Some(g.group_id);
                g.in_use = false;
                break;
            }
        }
        let gid = target_gid.ok_or(EINVAL)?;
        for gr in &mut self.grants {
            if gr.in_use && gr.group_id == gid {
                gr.in_use = false;
                gr.pending_commit = false;
            }
        }
        for ac in &mut self.acquires {
            if ac.in_use && ac.group_id == gid {
                ac.in_use = false;
            }
        }
        for m in &mut self.members {
            if m.in_use && m.group_id == gid {
                m.in_use = false;
            }
        }
        Ok(())
    }

    pub fn grant(
        &mut self,
        owner_file_id: u64,
        device_handle: u32,
        handle: u32,
        grant_file_id: u64,
    ) -> Result<(), i32> {
        if grant_file_id == 0 || grant_file_id == owner_file_id {
            return Err(EINVAL);
        }
        let mut gid = None;
        for g in &self.groups {
            if g.in_use
                && g.owner_file_id == owner_file_id
                && g.owner_device_handle == device_handle
                && g.owner_handle == handle
            {
                gid = Some(g.group_id);
                break;
            }
        }
        let gid = gid.ok_or(EINVAL)?;
        let mut free_idx = None;
        for (idx, gr) in self.grants.iter().enumerate() {
            if gr.in_use && gr.grant_file_id == grant_file_id {
                return Err(EINVAL);
            }
            if !gr.in_use && free_idx.is_none() {
                free_idx = Some(idx);
            }
        }
        let idx = free_idx.ok_or(ENOSPC)?;
        self.grants[idx] = SwapGroupGrantEntry {
            in_use: true,
            pending_commit: false,
            released_explicitly: false,
            pending_token: 0,
            grant_file_id,
            group_id: gid,
        };
        Ok(())
    }

    pub fn grant_rm_device(&self, grant_file_id: u64) -> Result<u32, i32> {
        for gr in &self.grants {
            if gr.in_use && !gr.pending_commit && gr.grant_file_id == grant_file_id {
                for g in &self.groups {
                    if g.in_use && g.group_id == gr.group_id {
                        return Ok(g.rm_device_id);
                    }
                }
            }
        }
        Err(EINVAL)
    }

    pub fn acquire(
        &mut self,
        acquirer_file_id: u64,
        acquirer_device_handle: u32,
        acquirer_rm_device_id: u32,
        grant_file_id: u64,
    ) -> Result<(u32, u64), i32> {
        if acquirer_file_id == 0 || acquirer_device_handle == 0 || grant_file_id == 0 {
            return Err(EINVAL);
        }
        let mut grant_idx = None;
        let mut gid = 0u32;
        for (idx, gr) in self.grants.iter().enumerate() {
            if gr.in_use && !gr.pending_commit && gr.grant_file_id == grant_file_id {
                grant_idx = Some(idx);
                gid = gr.group_id;
                break;
            }
        }
        let gi = grant_idx.ok_or(EINVAL)?;
        let mut valid_dev = false;
        for g in &self.groups {
            if g.in_use && g.group_id == gid && g.rm_device_id == acquirer_rm_device_id {
                valid_dev = true;
                break;
            }
        }
        if !valid_dev {
            return Err(EINVAL);
        }
        let mut free_idx = None;
        for (idx, ac) in self.acquires.iter().enumerate() {
            if !ac.in_use && free_idx.is_none() {
                free_idx = Some(idx);
            }
        }
        let ai = free_idx.ok_or(ENOSPC)?;
        let handle = self.alloc_handle();
        let tok = self.alloc_pending_token();
        self.acquires[ai] = SwapGroupAcquireEntry {
            in_use: true,
            pending_token: tok,
            acquirer_file_id,
            acquirer_device_handle,
            acquirer_handle: handle,
            group_id: gid,
        };
        // Reserve the grant slot until reply copyout commits or rolls back.
        self.grants[gi].pending_commit = true;
        self.grants[gi].released_explicitly = false;
        self.grants[gi].pending_token = tok;
        Ok((handle, tok))
    }

    /// Finalizes `ACQUIRE_SWAP_GROUP` after reply copyout succeeds, consuming ONLY the
    /// reserved one-shot grant slot matching `(grant_file_id, pending_token)` when its
    /// tentative acquisition is still live or was explicitly released via `release()`
    /// (un-reserving only when concurrent `FREE_DEVICE` teardown cleared it).
    pub fn commit_acquire(&mut self, grant_file_id: u64, pending_token: u64) {
        let mut found_acq = false;
        for ac in &mut self.acquires {
            if ac.in_use && ac.pending_token == pending_token {
                ac.pending_token = 0;
                found_acq = true;
                break;
            }
        }
        for gr in &mut self.grants {
            if gr.in_use
                && gr.pending_commit
                && gr.grant_file_id == grant_file_id
                && gr.pending_token == pending_token
            {
                if found_acq || gr.released_explicitly {
                    gr.in_use = false;
                }
                gr.pending_commit = false;
                gr.released_explicitly = false;
                gr.pending_token = 0;
                break;
            }
        }
    }

    /// Transactional rollback for `ACQUIRE_SWAP_GROUP` if reply copyout faults:
    /// removes ONLY the matching tentative acquired handle and un-reserves ONLY the
    /// reserved grant matching `pending_token` (never clearing a newer acquisition's reservation).
    pub fn rollback_acquire(
        &mut self,
        grant_file_id: u64,
        acquirer_file_id: u64,
        device_handle: u32,
        handle: u32,
        pending_token: u64,
    ) {
        for ac in &mut self.acquires {
            if ac.in_use
                && ac.pending_token == pending_token
                && ac.acquirer_file_id == acquirer_file_id
                && ac.acquirer_device_handle == device_handle
                && ac.acquirer_handle == handle
            {
                ac.in_use = false;
                ac.pending_token = 0;
                break;
            }
        }
        for gr in &mut self.grants {
            if gr.in_use
                && gr.pending_commit
                && gr.grant_file_id == grant_file_id
                && gr.pending_token == pending_token
            {
                let mut group_alive = false;
                for g in &self.groups {
                    if g.in_use && g.group_id == gr.group_id {
                        group_alive = true;
                        break;
                    }
                }
                if group_alive {
                    gr.pending_commit = false;
                    gr.released_explicitly = false;
                    gr.pending_token = 0;
                } else {
                    gr.in_use = false;
                    gr.pending_commit = false;
                    gr.released_explicitly = false;
                    gr.pending_token = 0;
                }
                break;
            }
        }
    }

    pub fn release(
        &mut self,
        acquirer_file_id: u64,
        device_handle: u32,
        handle: u32,
    ) -> Result<(), i32> {
        let mut found_gid = None;
        let mut released_tok = 0u64;
        for ac in &mut self.acquires {
            if ac.in_use
                && ac.acquirer_file_id == acquirer_file_id
                && ac.acquirer_device_handle == device_handle
                && ac.acquirer_handle == handle
            {
                found_gid = Some(ac.group_id);
                released_tok = ac.pending_token;
                ac.in_use = false;
                ac.pending_token = 0;
                break;
            }
        }
        let gid = found_gid.ok_or(EINVAL)?;
        if released_tok != 0 {
            for gr in &mut self.grants {
                if gr.in_use && gr.pending_commit && gr.pending_token == released_tok {
                    gr.released_explicitly = true;
                    break;
                }
            }
        }
        // Remove memberships acquired through this released handle without disturbing
        // memberships held via another live handle on the same device.
        for m in &mut self.members {
            if m.in_use
                && m.group_id == gid
                && m.file_id == acquirer_file_id
                && m.device_handle == device_handle
                && m.handle == handle
            {
                m.in_use = false;
            }
        }
        Ok(())
    }

    /// Joins a member to a swap group, returning `Ok(true)` if newly inserted or
    /// `Ok(false)` if the exact membership already existed prior to this call.
    pub fn join_is_new(
        &mut self,
        file_id: u64,
        device_handle: u32,
        handle: u32,
        member_id: u32,
    ) -> Result<bool, i32> {
        let gid = self
            .find_group_id(file_id, device_handle, handle)
            .ok_or(EINVAL)?;
        let mut free_idx = None;
        for (idx, m) in self.members.iter().enumerate() {
            if m.in_use
                && m.group_id == gid
                && m.file_id == file_id
                && m.device_handle == device_handle
                && m.handle == handle
                && m.member_id == member_id
            {
                return Ok(false);
            }
            if !m.in_use && free_idx.is_none() {
                free_idx = Some(idx);
            }
        }
        let idx = free_idx.ok_or(ENOSPC)?;
        self.members[idx] = SwapGroupMemberEntry {
            in_use: true,
            group_id: gid,
            file_id,
            device_handle,
            handle,
            member_id,
        };
        Ok(true)
    }

    pub fn join(
        &mut self,
        file_id: u64,
        device_handle: u32,
        handle: u32,
        member_id: u32,
    ) -> Result<(), i32> {
        self.join_is_new(file_id, device_handle, handle, member_id)
            .map(|_| ())
    }

    pub fn leave(
        &mut self,
        file_id: u64,
        device_handle: u32,
        handle: u32,
        member_id: u32,
    ) -> Result<(), i32> {
        if handle == 0 {
            if member_id == 0 {
                return Err(EINVAL);
            }
            for m in &mut self.members {
                if m.in_use
                    && m.file_id == file_id
                    && m.device_handle == device_handle
                    && m.member_id == member_id
                {
                    m.in_use = false;
                    return Ok(());
                }
            }
            return Err(EINVAL);
        }
        let gid = self
            .find_group_id(file_id, device_handle, handle)
            .ok_or(EINVAL)?;
        for m in &mut self.members {
            if m.in_use
                && m.group_id == gid
                && m.file_id == file_id
                && m.device_handle == device_handle
                && m.handle == handle
                && (member_id == 0 || m.member_id == member_id)
            {
                m.in_use = false;
                return Ok(());
            }
        }
        Err(EINVAL)
    }

    pub fn set_clip_list(
        &mut self,
        file_id: u64,
        device_handle: u32,
        handle: u32,
        n_clip_rects: u32,
    ) -> Result<(), i32> {
        let gid = self
            .find_group_id(file_id, device_handle, handle)
            .ok_or(EINVAL)?;
        for g in &mut self.groups {
            if g.in_use && g.group_id == gid {
                g.clip_rects_count = n_clip_rects;
                return Ok(());
            }
        }
        Err(EINVAL)
    }

    pub fn head_mask_disp0(&self, file_id: u64, device_handle: u32, handle: u32) -> Option<u32> {
        let gid = self.find_group_id(file_id, device_handle, handle)?;
        for g in &self.groups {
            if g.in_use && g.group_id == gid {
                return Some(g.head_mask_disp0);
            }
        }
        None
    }

    pub fn release_device(&mut self, file_id: u64, device_handle: u32) {
        let mut owned_gids = [0u32; MAX_SWAP_GROUPS];
        let mut n_gids = 0usize;
        for g in &mut self.groups {
            if g.in_use && g.owner_file_id == file_id && g.owner_device_handle == device_handle {
                if n_gids < owned_gids.len() {
                    owned_gids[n_gids] = g.group_id;
                    n_gids += 1;
                }
                g.in_use = false;
            }
        }
        for ac in &mut self.acquires {
            if ac.in_use
                && ac.acquirer_file_id == file_id
                && ac.acquirer_device_handle == device_handle
            {
                ac.in_use = false;
            }
        }
        for m in &mut self.members {
            if m.in_use && m.file_id == file_id && m.device_handle == device_handle {
                m.in_use = false;
            }
        }
        for &gid in &owned_gids[..n_gids] {
            for gr in &mut self.grants {
                if gr.in_use && gr.group_id == gid {
                    gr.in_use = false;
                }
            }
            for ac in &mut self.acquires {
                if ac.in_use && ac.group_id == gid {
                    ac.in_use = false;
                }
            }
            for m in &mut self.members {
                if m.in_use && m.group_id == gid {
                    m.in_use = false;
                }
            }
        }
    }

    pub fn release_file(&mut self, file_id: u64) {
        let mut owned_gids = [0u32; MAX_SWAP_GROUPS];
        let mut n_gids = 0usize;
        for g in &mut self.groups {
            if g.in_use && g.owner_file_id == file_id {
                if n_gids < owned_gids.len() {
                    owned_gids[n_gids] = g.group_id;
                    n_gids += 1;
                }
                g.in_use = false;
            }
        }
        for gr in &mut self.grants {
            if gr.in_use && gr.grant_file_id == file_id {
                gr.in_use = false;
            }
        }
        for ac in &mut self.acquires {
            if ac.in_use && ac.acquirer_file_id == file_id {
                ac.in_use = false;
            }
        }
        for m in &mut self.members {
            if m.in_use && m.file_id == file_id {
                m.in_use = false;
            }
        }
        for &gid in &owned_gids[..n_gids] {
            for gr in &mut self.grants {
                if gr.in_use && gr.group_id == gid {
                    gr.in_use = false;
                }
            }
            for ac in &mut self.acquires {
                if ac.in_use && ac.group_id == gid {
                    ac.in_use = false;
                }
            }
            for m in &mut self.members {
                if m.in_use && m.group_id == gid {
                    m.in_use = false;
                }
            }
        }
    }
}

// =========================================================================
// Dpy / Disp Attribute State, Vblank Sync & Sem Controls, Mux, Cmd 63/64
// =========================================================================

/// C-ABI valid-values descriptor matching 580.178.04 `NvKmsAttributeValidValuesCommonReply`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct NvkmsAttrValidValues {
    /// 0 = RANGE, 1 = BITMASK, 2 = BOOLEAN
    pub value_type: u32,
    /// Bit 0 = readable, Bit 1 = writable
    pub flags: u32,
    pub min_or_mask: i64,
    pub max_val: i64,
}

const ATTR_FLAG_READ: u32 = 1 << 0;
const ATTR_FLAG_WRITE: u32 = 1 << 1;

/// Returns the exact 580 attribute metadata `(default_val, valid_values)` for a DPY attribute.
pub const fn dpy_attr_spec(attr: u32) -> Option<(i64, NvkmsAttrValidValues)> {
    let rw = ATTR_FLAG_READ | ATTR_FLAG_WRITE;
    let ro = ATTR_FLAG_READ;
    match attr {
        0 => Some((
            100,
            NvkmsAttrValidValues {
                value_type: 0,
                flags: rw,
                min_or_mask: 0,
                max_val: 100,
            },
        )), // BacklightBrightness
        1 => Some((
            0,
            NvkmsAttrValidValues {
                value_type: 0,
                flags: ro,
                min_or_mask: 0,
                max_val: 8192,
            },
        )), // Scanline
        2 | 3 => Some((
            0,
            NvkmsAttrValidValues {
                value_type: 0,
                flags: ro,
                min_or_mask: 0,
                max_val: 3,
            },
        )), // HwHead / Head
        4 => Some((
            0,
            NvkmsAttrValidValues {
                value_type: 0,
                flags: rw,
                min_or_mask: 0,
                max_val: 2,
            },
        )), // RequestedDithering
        5 => Some((
            0,
            NvkmsAttrValidValues {
                value_type: 0,
                flags: rw,
                min_or_mask: 0,
                max_val: 4,
            },
        )), // RequestedDitheringMode
        6 => Some((
            0,
            NvkmsAttrValidValues {
                value_type: 0,
                flags: rw,
                min_or_mask: 0,
                max_val: 3,
            },
        )), // RequestedDitheringDepth
        7 => Some((
            0,
            NvkmsAttrValidValues {
                value_type: 2,
                flags: ro,
                min_or_mask: 0,
                max_val: 1,
            },
        )), // CurrentDithering
        8 => Some((
            0,
            NvkmsAttrValidValues {
                value_type: 0,
                flags: ro,
                min_or_mask: 0,
                max_val: 4,
            },
        )), // CurrentDitheringMode
        9 => Some((
            0,
            NvkmsAttrValidValues {
                value_type: 0,
                flags: ro,
                min_or_mask: 0,
                max_val: 3,
            },
        )), // CurrentDitheringDepth
        10 => Some((
            0,
            NvkmsAttrValidValues {
                value_type: 0,
                flags: rw,
                min_or_mask: -1024,
                max_val: 1023,
            },
        )), // DigitalVibrance
        11 => Some((
            0,
            NvkmsAttrValidValues {
                value_type: 0,
                flags: rw,
                min_or_mask: 0,
                max_val: 100,
            },
        )), // ImageSharpening
        12 => Some((
            0,
            NvkmsAttrValidValues {
                value_type: 2,
                flags: ro,
                min_or_mask: 0,
                max_val: 1,
            },
        )), // ImageSharpeningAvailable
        13 => Some((
            0,
            NvkmsAttrValidValues {
                value_type: 0,
                flags: ro,
                min_or_mask: 0,
                max_val: 100,
            },
        )), // ImageSharpeningDefault
        14 => Some((
            0,
            NvkmsAttrValidValues {
                value_type: 0,
                flags: rw,
                min_or_mask: 0,
                max_val: 2,
            },
        )), // RequestedColorSpace
        15 => Some((
            0,
            NvkmsAttrValidValues {
                value_type: 0,
                flags: ro,
                min_or_mask: 0,
                max_val: 3,
            },
        )), // CurrentColorSpace
        16 => Some((
            0,
            NvkmsAttrValidValues {
                value_type: 0,
                flags: rw,
                min_or_mask: 0,
                max_val: 1,
            },
        )), // RequestedColorRange
        17 => Some((
            0,
            NvkmsAttrValidValues {
                value_type: 0,
                flags: ro,
                min_or_mask: 0,
                max_val: 1,
            },
        )), // CurrentColorRange (stock enum ID 17)
        18 => Some((
            8,
            NvkmsAttrValidValues {
                value_type: 0,
                flags: ro,
                min_or_mask: 6,
                max_val: 10,
            },
        )), // CurrentColorBpc (stock enum ID 18)
        19 => Some((
            2,
            NvkmsAttrValidValues {
                value_type: 0,
                flags: ro,
                min_or_mask: 0,
                max_val: 4,
            },
        )), // DigitalSignal (stock enum ID 19; 2 = DISPLAYPORT)
        20 => Some((
            0,
            NvkmsAttrValidValues {
                value_type: 0,
                flags: ro,
                min_or_mask: 0,
                max_val: 3,
            },
        )), // DigitalLinkType (stock enum ID 20; 0 = SINGLE)
        21 => Some((
            20,
            NvkmsAttrValidValues {
                value_type: 0,
                flags: ro,
                min_or_mask: 0,
                max_val: 30,
            },
        )), // DisplayportLinkRate (stock enum ID 21)
        22 => Some((
            540,
            NvkmsAttrValidValues {
                value_type: 0,
                flags: ro,
                min_or_mask: 0,
                max_val: 2000,
            },
        )), // DisplayportLinkRate10MHz (stock enum ID 22)
        23 => Some((
            0,
            NvkmsAttrValidValues {
                value_type: 2,
                flags: rw,
                min_or_mask: 0,
                max_val: 1,
            },
        )), // DisplayportForceEnableFec (stock enum ID 23)
        24..=28 => Some((
            0,
            NvkmsAttrValidValues {
                value_type: 0,
                flags: ro,
                min_or_mask: 0,
                max_val: 2,
            },
        )), // FramelockDisplayConfig / UpdateGlsFramelock / RasterLock / UpdateFliplock / UpdateStereo
        29 => Some((
            0,
            NvkmsAttrValidValues {
                value_type: 0,
                flags: rw,
                min_or_mask: 0,
                max_val: 3,
            },
        )), // Dpms (stock enum ID 29)
        30 => Some((
            48,
            NvkmsAttrValidValues {
                value_type: 0,
                flags: ro,
                min_or_mask: 0,
                max_val: 240,
            },
        )), // VrrMinRefreshRate (stock enum ID 30)
        31 => Some((
            1,
            NvkmsAttrValidValues {
                value_type: 0,
                flags: ro,
                min_or_mask: 0,
                max_val: 4,
            },
        )), // DisplayportConnectorType (stock enum ID 31)
        32 | 33 => Some((
            0,
            NvkmsAttrValidValues {
                value_type: 2,
                flags: ro,
                min_or_mask: 0,
                max_val: 1,
            },
        )), // DisplayportIsMultiStream / SinkIsAudioCapable (stock enum IDs 32, 33)
        MAX_DPY_ATTR_ID => Some((
            1,
            NvkmsAttrValidValues {
                value_type: 0,
                flags: ro,
                min_or_mask: 0,
                max_val: 4,
            },
        )), // NumberOfHardwareHeadsUsed (stock enum ID 34)
        _ => None,
    }
}

/// Returns metadata `(default_val, valid_values)` for a DISP attribute (`0..=8`).
pub const fn disp_attr_spec(attr: u32) -> Option<(i64, NvkmsAttrValidValues)> {
    let rw = ATTR_FLAG_READ | ATTR_FLAG_WRITE;
    let ro = ATTR_FLAG_READ;
    match attr {
        0 => Some((
            0,
            NvkmsAttrValidValues {
                value_type: 2,
                flags: ro,
                min_or_mask: 0,
                max_val: 1,
            },
        )), // Stereo / Framelock capable
        1..=MAX_DISP_ATTR_ID => Some((
            0,
            NvkmsAttrValidValues {
                value_type: 0,
                flags: rw,
                min_or_mask: 0,
                max_val: 255,
            },
        )),
        _ => None,
    }
}

#[derive(Debug, Clone, Copy, Default)]
struct DpyAttrOverride {
    in_use: bool,
    rm_device_id: u32,
    dpy_id: u32,
    attr: u32,
    value: i64,
}

#[derive(Debug, Clone, Copy, Default)]
struct DispAttrOverride {
    in_use: bool,
    rm_device_id: u32,
    disp_handle: u32,
    attr: u32,
    value: i64,
}

#[derive(Debug, Clone, Copy, Default)]
struct VblankEntry {
    in_use: bool,
    file_id: u64,
    device_handle: u32,
    rm_device_id: u32,
    head: u32,
    handle: u32,
    /// Set only for semaphore controls (`accel_vblank_sems`); always false for sync objects.
    accelerated: bool,
}

/// Decoded CRC32 notifier values matching stock 580.178.04 `nvkms-dma.c:nvEvoReadCRC32Notifier`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Crc32Snapshot {
    pub valid: bool,
    pub compositor_crc32: u32,
    pub raster_generator_crc32: u32,
    pub output_crc32: u32,
}

/// Bitfield descriptor `(word_offset, base_bit, extent_bit)` matching `CRC32NotifierEntryRec`.
#[derive(Debug, Clone, Copy)]
pub struct Crc32BitField {
    pub word_offset: usize,
    pub base_bit: u32,
    pub extent_bit: u32,
}

impl Crc32BitField {
    pub const fn extract(&self, word: u32) -> u32 {
        if self.base_bit > self.extent_bit || self.extent_bit >= 32 {
            return 0;
        }
        let width = self.extent_bit - self.base_bit + 1;
        let mask = if width >= 32 {
            u32::MAX
        } else {
            (1u32 << width) - 1
        };
        (word >> self.base_bit) & mask
    }
}

/// Exact clean-room port of stock 580.178.04 `nvkms-dma.c:394-458` (`nvEvoReadCRC32Notifier`).
///
/// Reads `count` and `overflow` flags from `words[status_offset]`; if `overflow != 0`, aborts
/// and returns `Ok((0, None))` (matching stock `NVEvoCrc32NotifierFlagCrcOverflow`). Otherwise
/// clamps `count` to `entry_count` and extracts the latest frame's `(compositor, rg, output)`
/// CRC32 values from the notifier ring.
#[allow(clippy::too_many_arguments)]
pub fn decode_crc32_notifier(
    words: &[u32],
    entry_stride: usize,
    entry_count: usize,
    status_offset: usize,
    count_field: Crc32BitField,
    overflow_field: Crc32BitField,
    comp_field: Crc32BitField,
    rg_field: Crc32BitField,
    out_field: Crc32BitField,
) -> Result<(u32, Option<Crc32Snapshot>), i32> {
    if entry_stride == 0 || entry_count == 0 || status_offset >= words.len() {
        return Err(EINVAL);
    }
    let status_word = words[status_offset];
    if overflow_field.extract(status_word) != 0 {
        return Ok((0, None));
    }
    let mut count = count_field.extract(status_word) as usize;
    if count > entry_count {
        count = entry_count;
    }
    if count == 0 {
        return Ok((0, None));
    }
    let last_base = (count - 1).saturating_mul(entry_stride);
    let comp_idx = last_base
        .checked_add(comp_field.word_offset)
        .ok_or(EINVAL)?;
    let rg_idx = last_base.checked_add(rg_field.word_offset).ok_or(EINVAL)?;
    let out_idx = last_base.checked_add(out_field.word_offset).ok_or(EINVAL)?;
    if comp_idx >= words.len() || rg_idx >= words.len() || out_idx >= words.len() {
        return Err(EINVAL);
    }
    Ok((
        count as u32,
        Some(Crc32Snapshot {
            valid: true,
            compositor_crc32: comp_field.extract(words[comp_idx]),
            raster_generator_crc32: rg_field.extract(words[rg_idx]),
            output_crc32: out_field.extract(words[out_idx]),
        }),
    ))
}

pub struct DisplayControlState {
    dpy_attrs: [DpyAttrOverride; 64],
    disp_attrs: [DispAttrOverride; 32],
    next_vblank_sync_handle: u32,
    vblank_syncs: [VblankEntry; MAX_VBLANK_SYNC_OBJS],
    next_vblank_sem_handle: u32,
    vblank_sems: [VblankEntry; MAX_VBLANK_SEM_CTRLS],
    fliplock_group: [[u32; MAX_HEADS_PER_DISP as usize]; MAX_RM_DEVICES as usize],
    mux_state: [u32; MAX_RM_DEVICES as usize],
    cmd64_marks: [[u8; 32]; MAX_RM_DEVICES as usize], // 256-bit bitmap per device
}

impl Default for DisplayControlState {
    fn default() -> Self {
        Self::new()
    }
}

impl DisplayControlState {
    pub const fn new() -> Self {
        Self {
            dpy_attrs: [DpyAttrOverride {
                in_use: false,
                rm_device_id: 0,
                dpy_id: 0,
                attr: 0,
                value: 0,
            }; 64],
            disp_attrs: [DispAttrOverride {
                in_use: false,
                rm_device_id: 0,
                disp_handle: 0,
                attr: 0,
                value: 0,
            }; 32],
            next_vblank_sync_handle: 1,
            vblank_syncs: [VblankEntry {
                in_use: false,
                file_id: 0,
                device_handle: 0,
                rm_device_id: 0,
                head: 0,
                handle: 0,
                accelerated: false,
            }; MAX_VBLANK_SYNC_OBJS],
            next_vblank_sem_handle: 1,
            vblank_sems: [VblankEntry {
                in_use: false,
                file_id: 0,
                device_handle: 0,
                rm_device_id: 0,
                head: 0,
                handle: 0,
                accelerated: false,
            }; MAX_VBLANK_SEM_CTRLS],
            fliplock_group: [[0; MAX_HEADS_PER_DISP as usize]; MAX_RM_DEVICES as usize],
            mux_state: [1; MAX_RM_DEVICES as usize], // 1 = discrete GPU active
            cmd64_marks: [[0; 32]; MAX_RM_DEVICES as usize],
        }
    }

    pub fn set_dpy_attr(
        &mut self,
        rm_device_id: u32,
        dpy_id: u32,
        attr: u32,
        value: i64,
    ) -> Result<(), i32> {
        if rm_device_id >= MAX_RM_DEVICES || dpy_id == 0 {
            return Err(EINVAL);
        }
        let (_, spec) = dpy_attr_spec(attr).ok_or(EINVAL)?;
        if (spec.flags & ATTR_FLAG_WRITE) == 0 {
            return Err(EPERM);
        }
        if value < spec.min_or_mask || value > spec.max_val {
            return Err(EINVAL);
        }
        // DPMS (attr 29) is backed by live GSP monitor-power control (kms_set_monitor_power_gsp);
        // record the committed value so GET_DPY_ATTRIBUTE(29) reflects the active state.
        if attr == 29 {
            let mut free_idx = None;
            for (idx, e) in self.dpy_attrs.iter_mut().enumerate() {
                if e.in_use
                    && e.rm_device_id == rm_device_id
                    && e.dpy_id == dpy_id
                    && e.attr == attr
                {
                    e.value = value;
                    return Ok(());
                }
                if !e.in_use && free_idx.is_none() {
                    free_idx = Some(idx);
                }
            }
            let idx = free_idx.ok_or(ENOSPC)?;
            self.dpy_attrs[idx] = DpyAttrOverride {
                in_use: true,
                rm_device_id,
                dpy_id,
                attr,
                value,
            };
            return Ok(());
        }
        // Other DPY attribute writes are not wired to display hardware yet; do not store fake
        // readback overrides and report honest -EOPNOTSUPP.
        Err(EOPNOTSUPP)
    }

    pub fn get_dpy_attr(&self, rm_device_id: u32, dpy_id: u32, attr: u32) -> Result<i64, i32> {
        if rm_device_id >= MAX_RM_DEVICES || dpy_id == 0 {
            return Err(EINVAL);
        }
        let (default_val, _) = dpy_attr_spec(attr).ok_or(EINVAL)?;
        for e in &self.dpy_attrs {
            if e.in_use && e.rm_device_id == rm_device_id && e.dpy_id == dpy_id && e.attr == attr {
                return Ok(e.value);
            }
        }
        Ok(default_val)
    }

    pub fn set_disp_attr(
        &mut self,
        rm_device_id: u32,
        disp_handle: u32,
        attr: u32,
        value: i64,
    ) -> Result<(), i32> {
        if rm_device_id >= MAX_RM_DEVICES || disp_handle == 0 {
            return Err(EINVAL);
        }
        let (_, spec) = disp_attr_spec(attr).ok_or(EINVAL)?;
        if (spec.flags & ATTR_FLAG_WRITE) == 0 {
            return Err(EPERM);
        }
        if value < spec.min_or_mask || value > spec.max_val {
            return Err(EINVAL);
        }
        // No DISP attribute write is wired to display hardware yet; do not store fake
        // readback overrides and report honest -EOPNOTSUPP.
        Err(EOPNOTSUPP)
    }

    pub fn get_disp_attr(
        &self,
        rm_device_id: u32,
        disp_handle: u32,
        attr: u32,
    ) -> Result<i64, i32> {
        if rm_device_id >= MAX_RM_DEVICES || disp_handle == 0 {
            return Err(EINVAL);
        }
        let (default_val, _) = disp_attr_spec(attr).ok_or(EINVAL)?;
        for e in &self.disp_attrs {
            if e.in_use
                && e.rm_device_id == rm_device_id
                && e.disp_handle == disp_handle
                && e.attr == attr
            {
                return Ok(e.value);
            }
        }
        Ok(default_val)
    }

    /// Takes a free vblank-control slot and a nonzero wrapping handle.
    fn enable_vblank_entry(
        entries: &mut [VblankEntry],
        next: &mut u32,
        file_id: u64,
        device_handle: u32,
        rm_device_id: u32,
        head: u32,
        accelerated: bool,
    ) -> Result<u32, i32> {
        if file_id == 0
            || device_handle == 0
            || rm_device_id >= MAX_RM_DEVICES
            || head >= MAX_HEADS_PER_DISP
        {
            return Err(EINVAL);
        }
        let idx = entries.iter().position(|e| !e.in_use).ok_or(ENOSPC)?;
        let handle = *next;
        *next = next.wrapping_add(1);
        if *next == 0 {
            *next = 1;
        }
        entries[idx] = VblankEntry {
            in_use: true,
            file_id,
            device_handle,
            rm_device_id,
            head,
            handle,
            accelerated,
        };
        Ok(handle)
    }

    /// Ends the vblank control entry matching all four fields.
    fn disable_vblank_entry(
        entries: &mut [VblankEntry],
        file_id: u64,
        device_handle: u32,
        head: u32,
        handle: u32,
    ) -> Result<(), i32> {
        if file_id == 0 || device_handle == 0 || head >= MAX_HEADS_PER_DISP || handle == 0 {
            return Err(EINVAL);
        }
        let Some(entry) = entries.iter_mut().find(|e| {
            e.in_use
                && e.file_id == file_id
                && e.device_handle == device_handle
                && e.head == head
                && e.handle == handle
        }) else {
            return Err(EINVAL);
        };
        entry.in_use = false;
        Ok(())
    }

    pub fn enable_vblank_sync(
        &mut self,
        file_id: u64,
        device_handle: u32,
        rm_device_id: u32,
        head: u32,
    ) -> Result<u32, i32> {
        Self::enable_vblank_entry(
            &mut self.vblank_syncs,
            &mut self.next_vblank_sync_handle,
            file_id,
            device_handle,
            rm_device_id,
            head,
            false,
        )
    }

    pub fn disable_vblank_sync(
        &mut self,
        file_id: u64,
        device_handle: u32,
        head: u32,
        handle: u32,
    ) -> Result<(), i32> {
        Self::disable_vblank_entry(&mut self.vblank_syncs, file_id, device_handle, head, handle)
    }

    pub fn active_vblank_syncs_for_head(&self, rm_device_id: u32, head: u32) -> u32 {
        let mut count = 0u32;
        for e in &self.vblank_syncs {
            if e.in_use && e.rm_device_id == rm_device_id && e.head == head {
                count += 1;
            }
        }
        count
    }

    pub fn enable_vblank_sem(
        &mut self,
        file_id: u64,
        device_handle: u32,
        rm_device_id: u32,
        head: u32,
    ) -> Result<u32, i32> {
        Self::enable_vblank_entry(
            &mut self.vblank_sems,
            &mut self.next_vblank_sem_handle,
            file_id,
            device_handle,
            rm_device_id,
            head,
            false,
        )
    }

    pub fn disable_vblank_sem(
        &mut self,
        file_id: u64,
        device_handle: u32,
        head: u32,
        handle: u32,
    ) -> Result<(), i32> {
        Self::disable_vblank_entry(&mut self.vblank_sems, file_id, device_handle, head, handle)
    }

    pub fn accel_vblank_sems(&mut self, rm_device_id: u32, head_mask: u32) -> Result<u32, i32> {
        if rm_device_id >= MAX_RM_DEVICES {
            return Err(EINVAL);
        }
        let mut count = 0u32;
        for e in &mut self.vblank_sems {
            if e.in_use && e.rm_device_id == rm_device_id && ((head_mask & (1u32 << e.head)) != 0) {
                e.accelerated = true;
                count += 1;
            }
        }
        Ok(count)
    }

    pub fn set_fliplock_group(
        &mut self,
        rm_device_id: u32,
        head: u32,
        group_id: u32,
    ) -> Result<(), i32> {
        if rm_device_id >= MAX_RM_DEVICES || head >= MAX_HEADS_PER_DISP {
            return Err(EINVAL);
        }
        self.fliplock_group[rm_device_id as usize][head as usize] = group_id;
        Ok(())
    }

    pub fn switch_mux(&mut self, rm_device_id: u32, target_state: u32) -> Result<(), i32> {
        if rm_device_id >= MAX_RM_DEVICES || target_state > 2 {
            return Err(EINVAL);
        }
        if target_state != 0 {
            // Hardware display mux switching is not yet wired; do not pretend a switch succeeded.
            return Err(EOPNOTSUPP);
        }
        Ok(())
    }

    pub fn get_mux_state(&self, rm_device_id: u32) -> Result<u32, i32> {
        if rm_device_id >= MAX_RM_DEVICES {
            return Err(EINVAL);
        }
        Ok(self.mux_state[rm_device_id as usize])
    }

    /// Stock 580 `cmd = 64` (`_nv003283kms`): sets `device.slot[index] = 1` for `index <= 255`.
    pub fn mark_cmd64_slot(&mut self, rm_device_id: u32, index: u32) -> Result<(), i32> {
        if rm_device_id >= MAX_RM_DEVICES {
            return Err(EINVAL);
        }
        if index <= 0xff {
            let byte = (index / 8) as usize;
            let bit = 1u8 << (index % 8);
            self.cmd64_marks[rm_device_id as usize][byte] |= bit;
        }
        Ok(())
    }

    pub fn is_cmd64_marked(&self, rm_device_id: u32, index: u32) -> bool {
        if rm_device_id >= MAX_RM_DEVICES || index > 0xff {
            return false;
        }
        let byte = (index / 8) as usize;
        let bit = 1u8 << (index % 8);
        (self.cmd64_marks[rm_device_id as usize][byte] & bit) != 0
    }

    pub fn release_device(&mut self, file_id: u64, device_handle: u32) {
        for e in &mut self.vblank_syncs {
            if e.in_use && e.file_id == file_id && e.device_handle == device_handle {
                e.in_use = false;
            }
        }
        for e in &mut self.vblank_sems {
            if e.in_use && e.file_id == file_id && e.device_handle == device_handle {
                e.in_use = false;
            }
        }
    }

    pub fn release_file(&mut self, file_id: u64) {
        for e in &mut self.vblank_syncs {
            if e.in_use && e.file_id == file_id {
                e.in_use = false;
            }
        }
        for e in &mut self.vblank_sems {
            if e.in_use && e.file_id == file_id {
                e.in_use = false;
            }
        }
    }
}

/// Validates `NVKMS_IOCTL_DECLARE_EVENT_INTEREST` (`cmd = 33`) with full 580 event mask support.
pub const fn validate_event_interest_mask(address: u64, size: u32, mask: u32) -> Result<(), i32> {
    if address == 0 || size != 8 {
        return Err(EINVAL);
    }
    if (mask & !NVKMS_EVENT_INTEREST_VALID_MASK) != 0 {
        return Err(EINVAL);
    }
    Ok(())
}

/// Validates `NVKMS_IOCTL_ALLOC_SWAP_GROUP` (`cmd = 46`, 40 B) against live disp/head counts.
pub const fn validate_alloc_swap_group_live(
    address: u64,
    size: u32,
    head_masks: &[u32; 8],
    num_disps: u32,
    num_heads: u32,
) -> Result<(), i32> {
    if address == 0 || size != 40 {
        return Err(EINVAL);
    }
    let valid_head_bits = if num_heads >= 32 {
        u32::MAX
    } else if num_heads == 0 {
        0
    } else {
        (1u32 << num_heads) - 1
    };
    let mut i = 0;
    while i < 8 {
        if (i as u32) >= num_disps {
            if head_masks[i] != 0 {
                return Err(EINVAL);
            }
        } else if (head_masks[i] & !valid_head_bits) != 0 {
            return Err(EINVAL);
        }
        i += 1;
    }
    Ok(())
}

/// Helper verifying `EBUSY` is re-exported cleanly (kept for ownership/state callers).
pub const fn _state_error_codes_check() -> i32 {
    EBUSY
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn permissions_grant_acquire_revoke_lifecycle() {
        let mut pt = PermissionTable::new();
        let mut ms_payload = [0u8; PERM_PAYLOAD_BYTES];
        ms_payload[0] = 0x03; // two dpy/head bits set, rest zero
        let mut out_payload = [0u8; PERM_PAYLOAD_BYTES];

        assert_eq!(
            pt.grant(10, 1, 0, 20, PERM_TYPE_MODESET, &ms_payload),
            Ok(())
        );
        assert_eq!(pt.grant_rm_device(20), Ok(0));
        // Duplicate grant on same fd rejected.
        assert_eq!(
            pt.grant(10, 1, 0, 20, PERM_TYPE_FLIPPING, &ms_payload),
            Err(EINVAL)
        );
        // Wrong device fails acquire.
        assert_eq!(pt.acquire(30, 2, 1, 20, &mut out_payload), Err(EINVAL));
        // Matching device succeeds, preserves exact 128-byte union payload, and reserves slot.
        let (pt0, tok0) = pt.acquire(30, 2, 0, 20, &mut out_payload).unwrap();
        assert_eq!(pt0, PERM_TYPE_MODESET);
        assert_eq!(out_payload, ms_payload);
        // Tentative acquisition stays hidden until commit_acquire publishes it.
        assert!(!pt.has_permission(30, 0, PERM_TYPE_MODESET));
        // Reserved slot cannot be re-acquired while copyout is in progress.
        assert_eq!(pt.acquire(30, 2, 0, 20, &mut out_payload), Err(EINVAL));
        // Transactional rollback un-reserves exact slot even if other grants fill the table.
        pt.rollback_acquire(30, 2, 20, tok0);
        assert!(!pt.has_permission(30, 0, PERM_TYPE_MODESET));
        let (pt1, tok1) = pt.acquire(30, 2, 0, 20, &mut out_payload).unwrap();
        assert_eq!(pt1, PERM_TYPE_MODESET);
        pt.commit_acquire(20, tok1);
        assert!(pt.has_permission(30, 0, PERM_TYPE_MODESET));
        assert_eq!(pt.acquire(30, 2, 0, 20, &mut out_payload), Err(EINVAL));

        // FLIPPING byte-level layer mask (e.g. head 0 layer 0 = 0x01, head 1 layer 0 = 0x01,
        // upper words zero) preserved verbatim and subtracted bit-by-bit on explicit revoke.
        let mut flip_payload = [0u8; PERM_PAYLOAD_BYTES];
        flip_payload[0] = 0x01;
        flip_payload[1] = 0x01;
        assert_eq!(
            pt.grant(10, 2, 0, 21, PERM_TYPE_FLIPPING, &flip_payload),
            Ok(())
        );
        let (pt2, tok2) = pt.acquire(31, 3, 0, 21, &mut out_payload).unwrap();
        assert_eq!(pt2, PERM_TYPE_FLIPPING);
        pt.commit_acquire(21, tok2);
        assert_eq!(out_payload, flip_payload);

        // Freeing grantor device 1 clears acquired permissions from device 1 only.
        pt.release_device(10, 1);
        assert!(!pt.has_permission(30, 0, PERM_TYPE_MODESET));
        assert!(pt.has_permission(31, 0, PERM_TYPE_FLIPPING));

        // Explicit SUB_OWNER revocation rejected without modifying state.
        assert_eq!(
            pt.revoke_explicit(10, 0, PERM_TYPE_SUB_OWNERSHIP, &flip_payload),
            Err(EINVAL)
        );
        assert!(pt.has_permission(31, 0, PERM_TYPE_FLIPPING));

        // Explicit revocation subtracts head 0 bit while preserving head 1 bit.
        let mut sub_h0 = [0u8; PERM_PAYLOAD_BYTES];
        sub_h0[0] = 0x01;
        assert_eq!(
            pt.revoke_explicit(10, 0, PERM_TYPE_FLIPPING, &sub_h0),
            Ok(())
        );
        assert!(pt.has_permission(31, 0, PERM_TYPE_FLIPPING));
        let mut sub_h1 = [0u8; PERM_PAYLOAD_BYTES];
        sub_h1[1] = 0x01;
        assert_eq!(
            pt.revoke_explicit(10, 0, PERM_TYPE_FLIPPING, &sub_h1),
            Ok(())
        );
        assert!(!pt.has_permission(31, 0, PERM_TYPE_FLIPPING));

        // Tentative SUB_OWNER acquisition must not expose authority until commit_acquire.
        let zero_payload = [0u8; PERM_PAYLOAD_BYTES];
        assert_eq!(
            pt.grant(10, 2, 0, 23, PERM_TYPE_SUB_OWNERSHIP, &zero_payload),
            Ok(())
        );
        let (pt3, tok3) = pt.acquire(32, 3, 0, 23, &mut out_payload).unwrap();
        assert_eq!(pt3, PERM_TYPE_SUB_OWNERSHIP);
        assert!(!pt.has_permission(32, 0, PERM_TYPE_SUB_OWNERSHIP));
        pt.commit_acquire(23, tok3);
        assert!(pt.has_permission(32, 0, PERM_TYPE_SUB_OWNERSHIP));
        // Only the acquirer holds it: the granting file does not (IDLE_BASE_CHANNEL's SUB_OWNER gate relies on this).
        assert!(!pt.has_permission(10, 0, PERM_TYPE_SUB_OWNERSHIP));

        // Masked revoke during pending_commit reduces the reserved grant so rollback cannot restore revoked bits.
        let mut ms2 = [0u8; PERM_PAYLOAD_BYTES];
        ms2[0] = 0x03;
        assert_eq!(pt.grant(10, 2, 0, 24, PERM_TYPE_MODESET, &ms2), Ok(()));
        let (pt4, tok4) = pt.acquire(33, 4, 0, 24, &mut out_payload).unwrap();
        assert_eq!(pt4, PERM_TYPE_MODESET);
        assert_eq!(pt.revoke(10, 0, 1 << PERM_TYPE_MODESET, 0x01), Ok(()));
        pt.rollback_acquire(33, 4, 24, tok4);
        let (pt5, tok5) = pt.acquire(33, 4, 0, 24, &mut out_payload).unwrap();
        assert_eq!(pt5, PERM_TYPE_MODESET);
        assert_eq!(out_payload[0], 0x02);
        pt.commit_acquire(24, tok5);

        // Stale commit_acquire with an older token must NOT publish a newer tentative row
        // (tested on distinct acquirer file 34 so no prior committed grant masks the check).
        assert_eq!(pt.grant(10, 2, 0, 24, PERM_TYPE_MODESET, &ms2), Ok(()));
        let (pt6, tok6) = pt.acquire(34, 5, 0, 24, &mut out_payload).unwrap();
        assert_eq!(pt6, PERM_TYPE_MODESET);
        pt.commit_acquire(24, tok4);
        assert!(!pt.has_permission(34, 0, PERM_TYPE_MODESET));
        pt.rollback_acquire(34, 5, 24, tok6);
        assert!(!pt.has_permission(34, 0, PERM_TYPE_MODESET));
        assert!(pt.has_permission(33, 0, PERM_TYPE_MODESET));
        assert_eq!(pt.revoke(10, 0, 1 << PERM_TYPE_MODESET, 0), Ok(()));

        // Type-only revoke (dpy_mask == 0) removes all matching permissions regardless of payload.
        assert_eq!(
            pt.grant(10, 2, 0, 22, PERM_TYPE_MODESET, &ms_payload),
            Ok(())
        );
        let (pt7, tok7) = pt.acquire(30, 2, 0, 22, &mut out_payload).unwrap();
        assert_eq!(pt7, PERM_TYPE_MODESET);
        pt.commit_acquire(22, tok7);
        assert_eq!(pt.revoke(10, 0, 1 << PERM_TYPE_MODESET, 0), Ok(()));
        assert!(!pt.has_permission(30, 0, PERM_TYPE_MODESET));
        // Invalid revoke mask rejected.
        assert_eq!(pt.revoke(10, 0, 0x100, 0), Err(EINVAL));
    }

    #[test]
    fn deferred_fifo_register_unregister_and_cleanup() {
        let mut reg = DeferredFifoRegistry::new();
        assert_eq!(reg.register(0, 1, 5), Err(EINVAL));
        assert_eq!(reg.register(10, 1, 5), Err(EOPNOTSUPP));
        assert!(!reg.exists(10, 1, 1));
        assert_eq!(reg.unregister(10, 1, 1), Err(EINVAL));
    }

    #[test]
    fn swap_group_full_lifecycle_and_sharing() {
        let mut sg = SwapGroupRegistry::new();
        let mut masks = [0u32; 8];
        masks[0] = 0x1;
        // Rejected when num_disps == 0.
        assert_eq!(sg.alloc(10, 1, 0, &masks, 0, 0), Err(EINVAL));
        // Accepted when num_disps == 1, num_heads == 1.
        let h = sg.alloc(10, 1, 0, &masks, 1, 1).unwrap();
        assert_eq!(sg.join(10, 1, h, 77), Ok(()));
        assert_eq!(sg.set_clip_list(10, 1, h, 4), Ok(()));
        assert_eq!(sg.grant(10, 1, h, 99), Ok(()));
        assert_eq!(sg.grant_rm_device(99), Ok(0));
        let (ah, tok0) = sg.acquire(20, 2, 0, 99).unwrap();
        // Reserved slot cannot be re-acquired before commit/rollback.
        assert_eq!(sg.acquire(20, 2, 0, 99), Err(EINVAL));
        // Rollback un-reserves exact slot for retry even if acquirer device tore down first.
        sg.release_device(20, 2);
        sg.rollback_acquire(99, 20, 2, ah, tok0);
        let (ah, tok1) = sg.acquire(20, 3, 0, 99).unwrap();
        sg.commit_acquire(99, tok1);
        assert_eq!(sg.join(20, 3, ah, 88), Ok(()));
        // Releasing acquired handle removes its memberships without needing explicit leave.
        assert_eq!(sg.release(20, 3, ah), Ok(()));
        assert_eq!(sg.leave(10, 1, h, 77), Ok(()));
        assert_eq!(sg.free(10, 1, h), Ok(()));
        assert_eq!(sg.free(10, 1, h), Err(EINVAL));
        // Freeing group during in-flight acquire copyout prevents rollback from resurrecting grant,
        // and stale rollback must not clear a newer acquisition's reservation on the same grant_file_id.
        let h2 = sg.alloc(10, 1, 0, &masks, 1, 1).unwrap();
        assert_eq!(sg.grant(10, 1, h2, 100), Ok(()));
        let (ah2, tok2) = sg.acquire(20, 2, 0, 100).unwrap();
        assert_eq!(sg.free(10, 1, h2), Ok(()));
        let h3 = sg.alloc(10, 1, 0, &masks, 1, 1).unwrap();
        assert_eq!(sg.grant(10, 1, h3, 100), Ok(()));
        let (_ah3, tok3) = sg.acquire(20, 3, 0, 100).unwrap();
        sg.rollback_acquire(100, 20, 2, ah2, tok2);
        // Reservation for tok3 must still be held (not cleared by stale tok2 rollback).
        assert_eq!(sg.acquire(20, 4, 0, 100), Err(EINVAL));
        sg.commit_acquire(100, tok3);
        assert_eq!(sg.grant_rm_device(100), Err(EINVAL));
    }

    #[test]
    fn display_attrs_vblank_mux_and_cmd64_state() {
        let mut st = DisplayControlState::new();
        assert_eq!(st.set_dpy_attr(0, 1, 0, 50), Err(EOPNOTSUPP)); // BacklightBrightness unsupported
        assert_eq!(st.get_dpy_attr(0, 1, 0), Ok(100)); // unchanged default
        assert_eq!(st.get_dpy_attr(0, 1, 17), Ok(0)); // CurrentColorRange
        assert_eq!(st.get_dpy_attr(0, 1, 19), Ok(2)); // DigitalSignal = DISPLAYPORT
        assert_eq!(st.get_dpy_attr(0, 1, 10), Ok(0)); // DigitalVibrance default
        assert_eq!(st.set_dpy_attr(0, 1, 10, 256), Err(EOPNOTSUPP));
        assert_eq!(st.get_dpy_attr(0, 1, 10), Ok(0)); // unchanged default
        assert_eq!(st.set_dpy_attr(0, 1, 10, 5000), Err(EINVAL)); // out of range
        assert_eq!(st.set_dpy_attr(0, 1, 1, 10), Err(EPERM)); // Scanline read-only
        assert_eq!(st.get_dpy_attr(0, 1, 99), Err(EINVAL));

        assert_eq!(st.get_disp_attr(0, 1, 1), Ok(0));
        assert_eq!(st.set_disp_attr(0, 1, 1, 42), Err(EOPNOTSUPP));
        assert_eq!(st.get_disp_attr(0, 1, 1), Ok(0)); // unchanged default
        assert_eq!(st.set_disp_attr(0, 1, 0, 1), Err(EPERM)); // Backlight read-only
        assert_eq!(st.set_disp_attr(0, 1, 1, -1), Err(EINVAL)); // out of range

        let vs = st.enable_vblank_sync(10, 1, 0, 0).unwrap();
        assert_eq!(st.disable_vblank_sync(10, 1, 0, vs), Ok(()));
        let vsem = st.enable_vblank_sem(10, 1, 0, 0).unwrap();
        assert_eq!(st.accel_vblank_sems(0, 0x1), Ok(1));
        assert_eq!(st.disable_vblank_sem(10, 1, 0, vsem), Ok(()));

        assert_eq!(st.set_fliplock_group(0, 0, 3), Ok(()));
        assert_eq!(st.get_mux_state(0), Ok(1));
        assert_eq!(st.switch_mux(0, 2), Err(EOPNOTSUPP));
        assert_eq!(st.get_mux_state(0), Ok(1));
        assert_eq!(st.switch_mux(0, 0), Ok(()));
        assert_eq!(st.get_mux_state(0), Ok(1));
        assert_eq!(st.switch_mux(0, 3), Err(EINVAL));

        assert!(!st.is_cmd64_marked(0, 5));
        assert_eq!(st.mark_cmd64_slot(0, 5), Ok(()));
        assert!(st.is_cmd64_marked(0, 5));
    }

    #[test]
    fn crc32_notifier_decoder_matches_stock_580_nvkms_dma() {
        // Exact stock 580.178.04 clc37dcrcnotif.h descriptors:
        // STATUS_0: DONE=0:0, OVERFLOW=5:3, COUNT=27:16; ENTRY0: words 11..=13, stride 10.
        let count_f = Crc32BitField {
            word_offset: 0,
            base_bit: 16,
            extent_bit: 27,
        };
        let overflow_f = Crc32BitField {
            word_offset: 0,
            base_bit: 3,
            extent_bit: 5,
        };
        let comp_f = Crc32BitField {
            word_offset: 11,
            base_bit: 0,
            extent_bit: 31,
        };
        let rg_f = Crc32BitField {
            word_offset: 12,
            base_bit: 0,
            extent_bit: 31,
        };
        let out_f = Crc32BitField {
            word_offset: 13,
            base_bit: 0,
            extent_bit: 31,
        };
        let mut words = [0u32; 16];
        words[0] = (1u32 << 16) | 1u32; // COUNT=1, DONE=1, OVERFLOW=0
        words[11] = 0x1122_3344;
        words[12] = 0x5566_7788;
        words[13] = 0x99aa_bbcc;
        let (cnt, snap) =
            decode_crc32_notifier(&words, 10, 1, 0, count_f, overflow_f, comp_f, rg_f, out_f)
                .unwrap();
        assert_eq!(cnt, 1);
        let snap = snap.unwrap();
        assert_eq!(snap.compositor_crc32, 0x1122_3344);
        assert_eq!(snap.raster_generator_crc32, 0x5566_7788);
        assert_eq!(snap.output_crc32, 0x99aa_bbcc);

        // Overflow flag (bits 5:3) aborts readout with count=0, matching nvkms-dma.c:428-438.
        let mut overflow_words = words;
        overflow_words[0] = (1u32 << 16) | (1u32 << 3) | 1u32; // COMPOSITOR_OVERFLOW
        assert_eq!(
            decode_crc32_notifier(
                &overflow_words,
                10,
                1,
                0,
                count_f,
                overflow_f,
                comp_f,
                rg_f,
                out_f,
            ),
            Ok((0, None))
        );
    }
    #[test]
    fn vblank_sync_and_sem_share_the_slot_and_handle_rules() {
        let mut state = DisplayControlState::new();
        // Sync: first handle is 1, a second is 2.
        assert_eq!(state.enable_vblank_sync(1, 2, 0, 3), Ok(1));
        assert_eq!(state.active_vblank_syncs_for_head(0, 3), 1);
        assert_eq!(state.enable_vblank_sync(1, 2, 0, 3), Ok(2));
        assert_eq!(state.active_vblank_syncs_for_head(0, 3), 2);
        // Wrong file/head/handle is EINVAL and does not free the slot.
        assert_eq!(state.disable_vblank_sync(9, 2, 3, 1), Err(EINVAL));
        assert_eq!(state.disable_vblank_sync(1, 2, 4, 1), Err(EINVAL));
        assert_eq!(state.disable_vblank_sync(1, 2, 3, 99), Err(EINVAL));
        assert_eq!(state.active_vblank_syncs_for_head(0, 3), 2);
        assert_eq!(state.disable_vblank_sync(1, 2, 3, 1), Ok(()));
        assert_eq!(state.active_vblank_syncs_for_head(0, 3), 1);

        // Sem: same rules; a disabled handle is not accepted twice.
        assert_eq!(state.enable_vblank_sem(4, 5, 1, 6), Ok(1));
        assert_eq!(state.enable_vblank_sem(4, 5, 1, 6), Ok(2));
        assert_eq!(state.disable_vblank_sem(4, 5, 6, 2), Ok(()));
        assert_eq!(state.disable_vblank_sem(4, 5, 6, 2), Err(EINVAL));
    }

    #[test]
    fn vblank_handles_wrap_without_zero_and_tables_exhaust() {
        let mut state = DisplayControlState::new();
        state.next_vblank_sync_handle = u32::MAX;
        assert_eq!(state.enable_vblank_sync(1, 2, 0, 0), Ok(u32::MAX));
        assert_eq!(state.enable_vblank_sync(1, 2, 0, 0), Ok(1));
        for _ in 2..MAX_VBLANK_SYNC_OBJS {
            assert!(state.enable_vblank_sync(1, 2, 0, 0).is_ok());
        }
        assert_eq!(state.enable_vblank_sync(1, 2, 0, 0), Err(ENOSPC));

        let mut state = DisplayControlState::new();
        state.next_vblank_sem_handle = u32::MAX;
        assert_eq!(state.enable_vblank_sem(1, 2, 0, 0), Ok(u32::MAX));
        assert_eq!(state.enable_vblank_sem(1, 2, 0, 0), Ok(1));
    }
}
