//! Clean-room `#![no_std]` NVKMS 580.178.04 UAPI validation and device/ownership/swap-group
//! state machine, wired via FFI into `kernel-open/nvidia-modeset/nvidia_rs_modeset.c`.
//!
//! Reference table verified directly from `target/stock-580-kmods/nvidia-modeset.ko`
//! (`nvKmsIoctl` `.rodata+0x25ee0`, 66 entries, stride 72, `paramsSize` at `+0x18`).

pub mod modes;
pub mod state;

pub const EINVAL: i32 = -22;
pub const EPERM: i32 = -1;
pub const EBUSY: i32 = -16;
pub const ENOSPC: i32 = -28;
pub const EOPNOTSUPP: i32 = -95;

/// Stock `NV_MAX_DEVICES` upper bound on `rm_device_id`.
pub const MAX_RM_DEVICES: u32 = 32;

/// Minimum `ALLOC_DEVICE` size covering the reply header (`offset 624 + 52 bytes`).
pub const ALLOC_DEVICE_MIN_SIZE: u32 = 624 + 52;
pub const ALLOC_DEVICE_MAX_SIZE: u32 = 65536;

/// Exact 66-entry 580.178.04 `sizeof(struct NvKms*Params)` table dumped from
/// `target/stock-580-kmods/nvidia-modeset.ko` (`.rodata+0x25ee0`).
pub const NVKMS_PARAM_SIZES_580: [u32; 66] = [
    1512, 8, 172, 44, 20, 92, 37160, 720, 640, 171936, 52, 20, 72, 20, 36, 3112, 20, 152, 16, 16,
    12, 12, 32, 24, 40, 32, 24, 40, 20, 24, 16, 32, 48, 8, 8, 32, 24, 1196, 8, 8, 144, 140, 144,
    36, 12, 12, 40, 12, 2568, 1032, 32, 16, 12, 12, 24, 16, 12, 20, 20, 20, 328, 32, 16, 16, 12, 8,
];

/// Returns the exact stock 580.178.04 `paramsSize` for `cmd` (0 if out of range).
pub const fn param_size_580(cmd: u32) -> u32 {
    if (cmd as usize) < NVKMS_PARAM_SIZES_580.len() {
        NVKMS_PARAM_SIZES_580[cmd as usize]
    } else {
        0
    }
}

/// Validates `NVKMS_IOCTL_ALLOC_DEVICE` (`cmd = 0`) request parameters.
pub const fn validate_alloc_device(
    address: u64,
    size: u32,
    rm_device_id: u32,
    mig_device: u32,
) -> Result<(), i32> {
    if address == 0 || size < ALLOC_DEVICE_MIN_SIZE || size > ALLOC_DEVICE_MAX_SIZE {
        return Err(EINVAL);
    }
    if address > u64::MAX - (size as u64) {
        return Err(EINVAL);
    }
    if rm_device_id >= MAX_RM_DEVICES || mig_device != 0 {
        return Err(EINVAL);
    }
    Ok(())
}

/// Validates `NVKMS_IOCTL_FREE_DEVICE` (`cmd = 1`, 8 bytes) request parameters.
pub const fn validate_free_device(address: u64, size: u32, device_handle: u32) -> Result<(), i32> {
    if address == 0 || size < 4 || size > 65536 || device_handle == 0 {
        return Err(EINVAL);
    }
    Ok(())
}

/// Validates `NVKMS_IOCTL_QUERY_DISP` (`cmd = 2`, 172 bytes): validates buffer
/// size/alignment and rejects unknown `dispHandle` with `-EINVAL` (matching
/// stock `nvKmsQueryDisp`).
pub const fn validate_query_disp(
    address: u64,
    size: u32,
    device_exists: bool,
    disp_handle: u32,
    num_disps: u32,
) -> Result<(), i32> {
    if address == 0
        || size != 172
        || !device_exists
        || disp_handle == 0
        || num_disps == 0
        || disp_handle > num_disps
    {
        return Err(EINVAL);
    }
    Ok(())
}

/// Validates `NVKMS_IOCTL_QUERY_FRAMELOCK` (`cmd = 28`, 20 bytes): stock
/// `nvKmsQueryFrameLock` takes `NvKmsFrameLockHandle` (not a device handle) and
/// rejects unknown handles with `-EINVAL` when no Quadro Sync board is present.
pub const fn validate_query_framelock(
    address: u64,
    size: u32,
    framelock_handle: u32,
    num_framelocks: u32,
) -> Result<(), i32> {
    if address == 0 || size != 20 || framelock_handle == 0 || num_framelocks == 0 {
        return Err(EINVAL);
    }
    Ok(())
}

/// Validates `NVKMS_IOCTL_GET_NEXT_EVENT` (`cmd = 32`, 48 bytes) request parameters.
pub const fn validate_get_next_event(address: u64, size: u32) -> Result<(), i32> {
    if address == 0 || size != 48 {
        return Err(EINVAL);
    }
    Ok(())
}

/// Validates `NVKMS_IOCTL_FREE_SWAP_GROUP` (`cmd = 47`, 12 bytes) request parameters.
pub const fn validate_free_swap_group(
    address: u64,
    size: u32,
    device_handle: u32,
    swap_group_handle: u32,
) -> Result<(), i32> {
    if address == 0 || size != 12 || device_handle == 0 || swap_group_handle == 0 {
        return Err(EINVAL);
    }
    Ok(())
}

/// Validates `NVKMS_IOCTL_DECLARE_EVENT_INTEREST` (`cmd = 33`) request parameters.
pub const fn validate_event_interest(address: u64, size: u32, mask: u32) -> Result<(), i32> {
    if address == 0 || size != 8 {
        return Err(EINVAL);
    }
    if mask != 0 {
        return Err(EOPNOTSUPP);
    }
    Ok(())
}

/// Validates `NVKMS_IOCTL_ALLOC_SWAP_GROUP` (`cmd = 46`, 40 bytes in 580.178.04)
/// request parameters on a headless (`numDisps == 0`) device.
pub const fn validate_alloc_swap_group(
    address: u64,
    size: u32,
    head_masks: &[u32; 8],
) -> Result<(), i32> {
    if address == 0 || size != 40 {
        return Err(EINVAL);
    }
    let mut i = 0;
    while i < 8 {
        if head_masks[i] != 0 {
            return Err(EINVAL);
        }
        i += 1;
    }
    Ok(())
}

/// Validates `NVKMS_IOCTL_FRAMEBUFFER_CONSOLE_DISABLED` (`cmd = 65`) from userspace:
/// stock 580.178.04 (`_nv000413kms`) restricts this ioctl to kernel-mode clients.
pub const fn validate_fbcon_disabled_userspace(
    address: u64,
    size: u32,
    device_exists: bool,
) -> Result<(), i32> {
    if address == 0 || size != 8 || !device_exists {
        return Err(EINVAL);
    }
    Err(EPERM)
}

/// Module-wide exclusive display ownership table indexed by `rm_device_id < 32`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct OwnerEntry {
    pub in_use: bool,
    pub owner_file_id: u64,
    pub owner_device_handle: u32,
}

#[derive(Debug, Clone, Copy)]
pub struct OwnershipTable {
    entries: [OwnerEntry; MAX_RM_DEVICES as usize],
}

impl Default for OwnershipTable {
    fn default() -> Self {
        Self::new()
    }
}

impl OwnershipTable {
    pub const fn new() -> Self {
        Self {
            entries: [OwnerEntry {
                in_use: false,
                owner_file_id: 0,
                owner_device_handle: 0,
            }; MAX_RM_DEVICES as usize],
        }
    }

    pub fn grab(&mut self, rm_device_id: u32, file_id: u64, device_handle: u32) -> Result<(), i32> {
        if rm_device_id >= MAX_RM_DEVICES || device_handle == 0 {
            return Err(EINVAL);
        }
        let slot = &mut self.entries[rm_device_id as usize];
        if slot.in_use {
            if slot.owner_file_id == file_id && slot.owner_device_handle == device_handle {
                return Ok(());
            }
            return Err(EBUSY);
        }
        slot.in_use = true;
        slot.owner_file_id = file_id;
        slot.owner_device_handle = device_handle;
        Ok(())
    }

    pub fn release(
        &mut self,
        rm_device_id: u32,
        file_id: u64,
        device_handle: u32,
    ) -> Result<(), i32> {
        if rm_device_id >= MAX_RM_DEVICES || device_handle == 0 {
            return Err(EINVAL);
        }
        let slot = &mut self.entries[rm_device_id as usize];
        if !slot.in_use
            || slot.owner_file_id != file_id
            || slot.owner_device_handle != device_handle
        {
            return Err(EPERM);
        }
        slot.in_use = false;
        slot.owner_file_id = 0;
        slot.owner_device_handle = 0;
        Ok(())
    }

    pub fn is_owner(&self, rm_device_id: u32, file_id: u64, device_handle: u32) -> bool {
        if rm_device_id >= MAX_RM_DEVICES || device_handle == 0 {
            return false;
        }
        let slot = &self.entries[rm_device_id as usize];
        slot.in_use && slot.owner_file_id == file_id && slot.owner_device_handle == device_handle
    }

    pub fn release_device(&mut self, file_id: u64, device_handle: u32) {
        for slot in &mut self.entries {
            if slot.in_use
                && slot.owner_file_id == file_id
                && slot.owner_device_handle == device_handle
            {
                slot.in_use = false;
                slot.owner_file_id = 0;
                slot.owner_device_handle = 0;
            }
        }
    }

    pub fn release_all_for_file(&mut self, file_id: u64) {
        for slot in &mut self.entries {
            if slot.in_use && slot.owner_file_id == file_id {
                slot.in_use = false;
                slot.owner_file_id = 0;
                slot.owner_device_handle = 0;
            }
        }
    }
}

/// Maximum simultaneously registered NVKMS surfaces in `SurfaceRegistry`.
pub const MAX_SURFACES: usize = 64;
/// Maximum simultaneous fd-bound surface grants.
pub const MAX_SURFACE_GRANTS: usize = 64;
/// Maximum simultaneous acquired client surface handles.
pub const MAX_SURFACE_ACQUIRES: usize = 128;
/// Maximum NVKMS surface width/height in pixels.
pub const MAX_SURFACE_DIM_PX: u32 = 32768;
/// Stock 580.178.04 `NvKmsSurfaceMemoryFormatMax` (`NvKmsSurfaceMemoryFormatRF16GF16BF16XF16 = 35`).
pub const MAX_SURFACE_FORMAT: u32 = 35;

/// Returns `(plane_count, bytes_per_pixel_plane0)` for stock 580.178.04
/// `enum NvKmsSurfaceMemoryFormat` (`nvkms-format.h:53-92`).
pub const fn format_plane_count_and_bpp(format: u32) -> Option<(u8, u8)> {
    match format {
        0 => Some((1, 1)),            // I8
        1..=3 => Some((1, 2)),        // A1R5G5B5, X1R5G5B5, R5G6B5
        4..=9 => Some((1, 4)),        // A8R8G8B8 .. X8B8G8R8
        10 | 11 | 35 => Some((1, 8)), // RF16GF16BF16AF16, R16G16B16A16, RF16GF16BF16XF16
        12 => Some((1, 16)),          // RF32GF32BF32AF32
        13 | 14 => Some((1, 2)),      // Y8_U8__Y8_V8_N422, U8_Y8__V8_Y8_N422
        15..=20 => Some((2, 1)),      // 8-bit YUV semi-planar (2 planes)
        21..=32 => Some((2, 2)),      // 10/12-bit YUV semi-planar (2 planes)
        33 | 34 => Some((3, 1)),      // 8-bit YUV planar (3 planes)
        _ => None,
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
struct SurfaceEntry {
    in_use: bool,
    orphaned: bool,
    surface_id: u32,
    owner_file_id: u64,
    owner_device_handle: u32,
    rm_device_id: u32,
    owner_surface_handle: u32,
    backing_token: u64,
    acquire_count: u16,
    grant_count: u16,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
struct SurfaceGrantEntry {
    in_use: bool,
    grant_file_id: u64,
    surface_id: u32,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
struct SurfaceAcquireEntry {
    in_use: bool,
    acquirer_file_id: u64,
    acquirer_device_handle: u32,
    acquirer_surface_handle: u32,
    surface_id: u32,
}

/// `#![no_std]` NVKMS surface lifecycle registry implementing stock 580.178.04
/// `REGISTER_SURFACE` / `UNREGISTER_SURFACE` / `GRANT_SURFACE` /
/// `ACQUIRE_SURFACE` / `RELEASE_SURFACE` semantics, including orphaned-surface
/// lifetime preservation (`nvkms-api.h:2680-2708`).
#[derive(Debug, Clone, Copy)]
pub struct SurfaceRegistry {
    next_id: u32,
    next_handle: u32,
    surfaces: [SurfaceEntry; MAX_SURFACES],
    grants: [SurfaceGrantEntry; MAX_SURFACE_GRANTS],
    acquires: [SurfaceAcquireEntry; MAX_SURFACE_ACQUIRES],
    reaped_tokens: [u64; MAX_SURFACES],
    reaped_len: usize,
}

impl Default for SurfaceRegistry {
    fn default() -> Self {
        Self::new()
    }
}

impl SurfaceRegistry {
    pub const fn new() -> Self {
        Self {
            next_id: 1,
            next_handle: 1,
            surfaces: [SurfaceEntry {
                in_use: false,
                orphaned: false,
                surface_id: 0,
                owner_file_id: 0,
                owner_device_handle: 0,
                rm_device_id: 0,
                owner_surface_handle: 0,
                backing_token: 0,
                acquire_count: 0,
                grant_count: 0,
            }; MAX_SURFACES],
            grants: [SurfaceGrantEntry {
                in_use: false,
                grant_file_id: 0,
                surface_id: 0,
            }; MAX_SURFACE_GRANTS],
            acquires: [SurfaceAcquireEntry {
                in_use: false,
                acquirer_file_id: 0,
                acquirer_device_handle: 0,
                acquirer_surface_handle: 0,
                surface_id: 0,
            }; MAX_SURFACE_ACQUIRES],
            reaped_tokens: [0; MAX_SURFACES],
            reaped_len: 0,
        }
    }

    fn id_in_use(&self, id: u32) -> bool {
        let mut i = 0;
        while i < MAX_SURFACES {
            if self.surfaces[i].in_use && self.surfaces[i].surface_id == id {
                return true;
            }
            i += 1;
        }
        false
    }

    fn handle_in_use(&self, h: u32) -> bool {
        let mut i = 0;
        while i < MAX_SURFACES {
            if self.surfaces[i].in_use && self.surfaces[i].owner_surface_handle == h {
                return true;
            }
            i += 1;
        }
        let mut a = 0;
        while a < MAX_SURFACE_ACQUIRES {
            if self.acquires[a].in_use && self.acquires[a].acquirer_surface_handle == h {
                return true;
            }
            a += 1;
        }
        false
    }

    fn alloc_id(&mut self) -> u32 {
        loop {
            let id = self.next_id;
            self.next_id = self.next_id.wrapping_add(1);
            if id != 0 && !self.id_in_use(id) {
                return id;
            }
        }
    }

    fn alloc_handle(&mut self) -> u32 {
        loop {
            let h = self.next_handle;
            self.next_handle = self.next_handle.wrapping_add(1);
            if h != 0 && !self.handle_in_use(h) {
                return h;
            }
        }
    }

    fn reap_if_unused(&mut self, idx: usize) {
        let s = &mut self.surfaces[idx];
        if s.in_use && s.orphaned && s.acquire_count == 0 && s.grant_count == 0 {
            let tok = s.backing_token;
            *s = SurfaceEntry::default();
            if tok != 0 && self.reaped_len < MAX_SURFACES {
                self.reaped_tokens[self.reaped_len] = tok;
                self.reaped_len += 1;
            }
        }
    }

    /// Pops the next opaque backing token for a surface that has been fully
    /// reaped (orphaned with zero remaining acquires and grants). Returns `0`
    /// when no reaped backings are pending.
    pub fn pop_reaped_backing(&mut self) -> u64 {
        if self.reaped_len == 0 {
            return 0;
        }
        self.reaped_len -= 1;
        let tok = self.reaped_tokens[self.reaped_len];
        self.reaped_tokens[self.reaped_len] = 0;
        tok
    }

    /// Registers a surface for `(file_id, device_handle)` on `rm_device_id` with
    /// an optional opaque kernel `backing_token` retained until the surface is reaped.
    #[allow(clippy::too_many_arguments)]
    pub fn register_with_backing(
        &mut self,
        file_id: u64,
        device_handle: u32,
        rm_device_id: u32,
        use_fd: bool,
        plane0_fd: i32,
        plane0_offset: u64,
        plane0_pitch: u32,
        plane0_size: u64,
        width: u32,
        height: u32,
        layout: u32,
        format: u32,
        backing_token: u64,
    ) -> Result<u32, i32> {
        if file_id == 0 || device_handle == 0 || rm_device_id >= MAX_RM_DEVICES {
            return Err(EINVAL);
        }
        if !use_fd || plane0_fd < 0 {
            return Err(EINVAL);
        }
        if (width == 0) != (height == 0)
            || width > MAX_SURFACE_DIM_PX
            || height > MAX_SURFACE_DIM_PX
        {
            return Err(EINVAL);
        }
        if layout > 1 {
            return Err(EINVAL);
        }
        let (plane_count, bpp) = match format_plane_count_and_bpp(format) {
            Some(v) => v,
            None => return Err(EINVAL),
        };
        // Only single-plane surface registration is wired; reject multi-plane formats explicitly.
        if plane_count != 1 {
            return Err(EOPNOTSUPP);
        }
        if plane0_size == 0 || (plane0_offset & 1023) != 0 || plane0_offset >= plane0_size {
            return Err(EINVAL);
        }
        if plane0_pitch == 0 || (layout == 1 && (plane0_pitch & 255) != 0) {
            return Err(EINVAL);
        }
        // Validate pixel row fits byte pitch and complete plane extent fits plane0_size.
        let row_bytes = if layout == 1 {
            u64::from(plane0_pitch)
        } else {
            match u64::from(plane0_pitch).checked_mul(64) {
                Some(v) => v,
                None => return Err(EINVAL),
            }
        };
        let min_row_bytes = match u64::from(width).checked_mul(u64::from(bpp)) {
            Some(v) => v,
            None => return Err(EINVAL),
        };
        if row_bytes < min_row_bytes {
            return Err(EINVAL);
        }
        let plane_bytes = match row_bytes.checked_mul(u64::from(height)) {
            Some(v) => v,
            None => return Err(EINVAL),
        };
        let plane_end = match plane0_offset.checked_add(plane_bytes) {
            Some(v) => v,
            None => return Err(EINVAL),
        };
        if plane_end > plane0_size {
            return Err(EINVAL);
        }
        let mut free_idx = None;
        let mut i = 0;
        while i < MAX_SURFACES {
            if !self.surfaces[i].in_use {
                free_idx = Some(i);
                break;
            }
            i += 1;
        }
        let idx = match free_idx {
            Some(v) => v,
            None => return Err(ENOSPC),
        };
        let id = self.alloc_id();
        let handle = self.alloc_handle();
        self.surfaces[idx] = SurfaceEntry {
            in_use: true,
            orphaned: false,
            surface_id: id,
            owner_file_id: file_id,
            owner_device_handle: device_handle,
            rm_device_id,
            owner_surface_handle: handle,
            backing_token,
            acquire_count: 0,
            grant_count: 0,
        };
        Ok(handle)
    }

    /// Convenience wrapper around [`Self::register_with_backing`] with `backing_token = 0`.
    #[allow(clippy::too_many_arguments)]
    pub fn register(
        &mut self,
        file_id: u64,
        device_handle: u32,
        rm_device_id: u32,
        use_fd: bool,
        plane0_fd: i32,
        plane0_offset: u64,
        plane0_pitch: u32,
        plane0_size: u64,
        width: u32,
        height: u32,
        layout: u32,
        format: u32,
    ) -> Result<u32, i32> {
        self.register_with_backing(
            file_id,
            device_handle,
            rm_device_id,
            use_fd,
            plane0_fd,
            plane0_offset,
            plane0_pitch,
            plane0_size,
            width,
            height,
            layout,
            format,
            0,
        )
    }

    /// Returns `true` if `surface_handle` is a live owned or acquired surface for `(file_id, device_handle)`.
    pub fn exists(&self, file_id: u64, device_handle: u32, surface_handle: u32) -> bool {
        if file_id == 0 || device_handle == 0 || surface_handle == 0 {
            return false;
        }
        let mut i = 0;
        while i < MAX_SURFACES {
            let s = &self.surfaces[i];
            if s.in_use
                && !s.orphaned
                && s.owner_file_id == file_id
                && s.owner_device_handle == device_handle
                && s.owner_surface_handle == surface_handle
            {
                return true;
            }
            i += 1;
        }
        let mut a = 0;
        while a < MAX_SURFACE_ACQUIRES {
            let ac = &self.acquires[a];
            if ac.in_use
                && ac.acquirer_file_id == file_id
                && ac.acquirer_device_handle == device_handle
                && ac.acquirer_surface_handle == surface_handle
            {
                return true;
            }
            a += 1;
        }
        false
    }

    /// Unregisters a surface owned by `(file_id, device_handle, surface_handle)`.
    /// Rejects userspace `skip_sync == true` with `EINVAL`. For a valid device,
    /// unregistering an absent surface handle is a successful no-op matching stock
    /// `nvkms.c`. If acquiring clients or grant fds still reference the surface,
    /// marks it orphaned until all references are released (`nvkms-api.h:2680-2708`).
    pub fn unregister(
        &mut self,
        file_id: u64,
        device_handle: u32,
        surface_handle: u32,
        skip_sync: bool,
    ) -> Result<(), i32> {
        if file_id == 0 || device_handle == 0 || skip_sync {
            return Err(EINVAL);
        }
        if surface_handle == 0 {
            return Ok(());
        }
        let mut i = 0;
        while i < MAX_SURFACES {
            let s = &mut self.surfaces[i];
            if s.in_use
                && !s.orphaned
                && s.owner_file_id == file_id
                && s.owner_device_handle == device_handle
                && s.owner_surface_handle == surface_handle
            {
                s.orphaned = true;
                s.owner_file_id = 0;
                s.owner_device_handle = 0;
                s.owner_surface_handle = 0;
                self.reap_if_unused(i);
                return Ok(());
            }
            i += 1;
        }
        Ok(())
    }

    /// Associates a fresh `/dev/nvidia-modeset` fd (`grant_file_id`) with an
    /// active registered surface (`NVKMS_IOCTL_GRANT_SURFACE`).
    pub fn grant(
        &mut self,
        owner_file_id: u64,
        device_handle: u32,
        surface_handle: u32,
        grant_file_id: u64,
    ) -> Result<(), i32> {
        if owner_file_id == 0
            || device_handle == 0
            || surface_handle == 0
            || grant_file_id == 0
            || grant_file_id == owner_file_id
        {
            return Err(EINVAL);
        }
        // Reject duplicate grant on the same fd.
        let mut g = 0;
        while g < MAX_SURFACE_GRANTS {
            if self.grants[g].in_use && self.grants[g].grant_file_id == grant_file_id {
                return Err(EINVAL);
            }
            g += 1;
        }
        let mut surf_idx = None;
        let mut i = 0;
        while i < MAX_SURFACES {
            let s = &self.surfaces[i];
            if s.in_use
                && !s.orphaned
                && s.owner_file_id == owner_file_id
                && s.owner_device_handle == device_handle
                && s.owner_surface_handle == surface_handle
            {
                surf_idx = Some(i);
                break;
            }
            i += 1;
        }
        let sidx = match surf_idx {
            Some(v) => v,
            None => return Err(EINVAL),
        };
        let mut free_g = None;
        g = 0;
        while g < MAX_SURFACE_GRANTS {
            if !self.grants[g].in_use {
                free_g = Some(g);
                break;
            }
            g += 1;
        }
        let gidx = match free_g {
            Some(v) => v,
            None => return Err(ENOSPC),
        };
        let sid = self.surfaces[sidx].surface_id;
        self.surfaces[sidx].grant_count = self.surfaces[sidx].grant_count.saturating_add(1);
        self.grants[gidx] = SurfaceGrantEntry {
            in_use: true,
            grant_file_id,
            surface_id: sid,
        };
        Ok(())
    }

    /// Returns the `rm_device_id` of the non-orphaned surface bound to `grant_file_id`.
    pub fn grant_target_rm_device_id(&self, grant_file_id: u64) -> Option<u32> {
        let mut g = 0;
        while g < MAX_SURFACE_GRANTS {
            if self.grants[g].in_use && self.grants[g].grant_file_id == grant_file_id {
                let sid = self.grants[g].surface_id;
                let mut i = 0;
                while i < MAX_SURFACES {
                    let s = &self.surfaces[i];
                    if s.in_use && !s.orphaned && s.surface_id == sid {
                        return Some(s.rm_device_id);
                    }
                    i += 1;
                }
                return None;
            }
            g += 1;
        }
        None
    }

    /// Acquires a granted surface into `(acquirer_file_id, acquirer_device_handle)`'s
    /// handle namespace (`NVKMS_IOCTL_ACQUIRE_SURFACE`).
    pub fn acquire(
        &mut self,
        acquirer_file_id: u64,
        acquirer_device_handle: u32,
        acquirer_rm_device_id: u32,
        grant_file_id: u64,
    ) -> Result<u32, i32> {
        if acquirer_file_id == 0 || acquirer_device_handle == 0 || grant_file_id == 0 {
            return Err(EINVAL);
        }
        let mut sid = 0u32;
        let mut g = 0;
        while g < MAX_SURFACE_GRANTS {
            if self.grants[g].in_use && self.grants[g].grant_file_id == grant_file_id {
                sid = self.grants[g].surface_id;
                break;
            }
            g += 1;
        }
        if sid == 0 {
            return Err(EINVAL);
        }
        let mut surf_idx = None;
        let mut i = 0;
        while i < MAX_SURFACES {
            let s = &self.surfaces[i];
            if s.in_use
                && !s.orphaned
                && s.surface_id == sid
                && s.rm_device_id == acquirer_rm_device_id
            {
                surf_idx = Some(i);
                break;
            }
            i += 1;
        }
        let sidx = match surf_idx {
            Some(v) => v,
            None => return Err(EINVAL),
        };
        let mut free_a = None;
        let mut a = 0;
        while a < MAX_SURFACE_ACQUIRES {
            if !self.acquires[a].in_use {
                free_a = Some(a);
                break;
            }
            a += 1;
        }
        let aidx = match free_a {
            Some(v) => v,
            None => return Err(ENOSPC),
        };
        let handle = self.alloc_handle();
        self.surfaces[sidx].acquire_count = self.surfaces[sidx].acquire_count.saturating_add(1);
        self.acquires[aidx] = SurfaceAcquireEntry {
            in_use: true,
            acquirer_file_id,
            acquirer_device_handle,
            acquirer_surface_handle: handle,
            surface_id: sid,
        };
        Ok(handle)
    }

    /// Releases an acquired surface handle (`NVKMS_IOCTL_RELEASE_SURFACE`).
    /// For a valid device, releasing an absent acquired handle is a successful
    /// no-op matching stock `nvkms.c`.
    pub fn release(
        &mut self,
        acquirer_file_id: u64,
        device_handle: u32,
        surface_handle: u32,
    ) -> Result<(), i32> {
        if acquirer_file_id == 0 || device_handle == 0 {
            return Err(EINVAL);
        }
        if surface_handle == 0 {
            return Ok(());
        }
        let mut a = 0;
        while a < MAX_SURFACE_ACQUIRES {
            if self.acquires[a].in_use
                && self.acquires[a].acquirer_file_id == acquirer_file_id
                && self.acquires[a].acquirer_device_handle == device_handle
                && self.acquires[a].acquirer_surface_handle == surface_handle
            {
                let sid = self.acquires[a].surface_id;
                self.acquires[a] = SurfaceAcquireEntry::default();
                let mut i = 0;
                while i < MAX_SURFACES {
                    if self.surfaces[i].in_use && self.surfaces[i].surface_id == sid {
                        self.surfaces[i].acquire_count =
                            self.surfaces[i].acquire_count.saturating_sub(1);
                        self.reap_if_unused(i);
                        break;
                    }
                    i += 1;
                }
                return Ok(());
            }
            a += 1;
        }
        Ok(())
    }

    /// Cleans up all surfaces owned by or acquired under `(file_id, device_handle)`.
    pub fn release_device(&mut self, file_id: u64, device_handle: u32) {
        let mut a = 0;
        while a < MAX_SURFACE_ACQUIRES {
            if self.acquires[a].in_use
                && self.acquires[a].acquirer_file_id == file_id
                && self.acquires[a].acquirer_device_handle == device_handle
            {
                let sid = self.acquires[a].surface_id;
                self.acquires[a] = SurfaceAcquireEntry::default();
                let mut i = 0;
                while i < MAX_SURFACES {
                    if self.surfaces[i].in_use && self.surfaces[i].surface_id == sid {
                        self.surfaces[i].acquire_count =
                            self.surfaces[i].acquire_count.saturating_sub(1);
                        self.reap_if_unused(i);
                        break;
                    }
                    i += 1;
                }
            }
            a += 1;
        }
        let mut i = 0;
        while i < MAX_SURFACES {
            if self.surfaces[i].in_use
                && !self.surfaces[i].orphaned
                && self.surfaces[i].owner_file_id == file_id
                && self.surfaces[i].owner_device_handle == device_handle
            {
                self.surfaces[i].orphaned = true;
                self.surfaces[i].owner_file_id = 0;
                self.surfaces[i].owner_device_handle = 0;
                self.surfaces[i].owner_surface_handle = 0;
                self.reap_if_unused(i);
            }
            i += 1;
        }
    }

    /// Cleans up all registrations, acquisitions, and grants associated with `file_id`.
    pub fn release_file(&mut self, file_id: u64) {
        let mut g = 0;
        while g < MAX_SURFACE_GRANTS {
            if self.grants[g].in_use && self.grants[g].grant_file_id == file_id {
                let sid = self.grants[g].surface_id;
                self.grants[g] = SurfaceGrantEntry::default();
                let mut i = 0;
                while i < MAX_SURFACES {
                    if self.surfaces[i].in_use && self.surfaces[i].surface_id == sid {
                        self.surfaces[i].grant_count =
                            self.surfaces[i].grant_count.saturating_sub(1);
                        self.reap_if_unused(i);
                        break;
                    }
                    i += 1;
                }
            }
            g += 1;
        }
        let mut a = 0;
        while a < MAX_SURFACE_ACQUIRES {
            if self.acquires[a].in_use && self.acquires[a].acquirer_file_id == file_id {
                let sid = self.acquires[a].surface_id;
                self.acquires[a] = SurfaceAcquireEntry::default();
                let mut i = 0;
                while i < MAX_SURFACES {
                    if self.surfaces[i].in_use && self.surfaces[i].surface_id == sid {
                        self.surfaces[i].acquire_count =
                            self.surfaces[i].acquire_count.saturating_sub(1);
                        self.reap_if_unused(i);
                        break;
                    }
                    i += 1;
                }
            }
            a += 1;
        }
        let mut i = 0;
        while i < MAX_SURFACES {
            if self.surfaces[i].in_use
                && !self.surfaces[i].orphaned
                && self.surfaces[i].owner_file_id == file_id
            {
                self.surfaces[i].orphaned = true;
                self.surfaces[i].owner_file_id = 0;
                self.surfaces[i].owner_device_handle = 0;
                self.surfaces[i].owner_surface_handle = 0;
                self.reap_if_unused(i);
            }
            i += 1;
        }
    }
}

/// Maximum number of display heads supported by NVKMS (`NVKMS_MAX_HEADS_PER_DISP`).
pub const MAX_HEADS_PER_DISP: u32 = 8;

/// Maximum clip rects accepted by `NVKMS_IOCTL_SET_SWAP_GROUP_CLIP_LIST`.
pub const MAX_SWAP_GROUP_CLIP_RECTS: u32 = 4096;

#[inline]
const fn check_addr_and_size(address: u64, size: u32, expected: u32) -> Result<(), i32> {
    if address == 0 || size != expected || address > u64::MAX - (size as u64) {
        return Err(EINVAL);
    }
    Ok(())
}

/// Validates `NVKMS_IOCTL_SET_CURSOR_IMAGE` (`cmd = 10`, 52 bytes).
pub const fn validate_set_cursor_image(
    address: u64,
    size: u32,
    device_handle: u32,
    disp_handle: u32,
    head: u32,
) -> Result<(), i32> {
    if check_addr_and_size(address, size, 52).is_err()
        || device_handle == 0
        || disp_handle == 0
        || head >= MAX_HEADS_PER_DISP
    {
        return Err(EINVAL);
    }
    Ok(())
}

/// Validates `NVKMS_IOCTL_MOVE_CURSOR` (`cmd = 11`, 20 bytes).
pub const fn validate_move_cursor(
    address: u64,
    size: u32,
    device_handle: u32,
    disp_handle: u32,
    head: u32,
) -> Result<(), i32> {
    if check_addr_and_size(address, size, 20).is_err()
        || device_handle == 0
        || disp_handle == 0
        || head >= MAX_HEADS_PER_DISP
    {
        return Err(EINVAL);
    }
    Ok(())
}

/// Validates `NVKMS_IOCTL_SET_LUT` (`cmd = 12`, 72 bytes).
pub const fn validate_set_lut(
    address: u64,
    size: u32,
    device_handle: u32,
    disp_handle: u32,
    head: u32,
) -> Result<(), i32> {
    if check_addr_and_size(address, size, 72).is_err()
        || device_handle == 0
        || disp_handle == 0
        || head >= MAX_HEADS_PER_DISP
    {
        return Err(EINVAL);
    }
    Ok(())
}

/// Validates `NVKMS_IOCTL_CHECK_LUT_NOTIFIER` (`cmd = 13`, 20 bytes).
pub const fn validate_check_lut_notifier(
    address: u64,
    size: u32,
    device_handle: u32,
    disp_handle: u32,
    head: u32,
) -> Result<(), i32> {
    if check_addr_and_size(address, size, 20).is_err()
        || device_handle == 0
        || disp_handle == 0
        || head >= MAX_HEADS_PER_DISP
    {
        return Err(EINVAL);
    }
    Ok(())
}

/// Validates `NVKMS_IOCTL_IDLE_BASE_CHANNEL` (`cmd = 14`, 36 bytes). [D] stock 580.178.04 table entry:
/// paramSize 0x24, copy-in 0x14 at +0 (`deviceHandle`, `subDevicesPerHead[4]`), copy-out 0x10 at +0x14
/// (`stopSubDevicesPerHead[4]`); there is no disp handle and no mask range check. A zero `deviceHandle` is not
/// refused here: stock's handle lookup fails and the ioctl returns `-EPERM` from the owner gate.
pub const fn validate_idle_base_channel(
    address: u64,
    size: u32,
    device_handle: u32,
) -> Result<(), i32> {
    let _ = device_handle;
    if check_addr_and_size(address, size, 36).is_err() {
        return Err(EINVAL);
    }
    Ok(())
}

/// Validates `NVKMS_IOCTL_DECLARE_DYNAMIC_DPY_INTEREST` (`cmd = 16`, 20 bytes).
pub const fn validate_declare_dynamic_dpy_interest(
    address: u64,
    size: u32,
    device_handle: u32,
    disp_handle: u32,
    dpy_id: u32,
) -> Result<(), i32> {
    if check_addr_and_size(address, size, 20).is_err()
        || device_handle == 0
        || disp_handle == 0
        || dpy_id == 0
    {
        return Err(EINVAL);
    }
    Ok(())
}

/// Validates `NVKMS_IOCTL_GRANT_PERMISSIONS` (`cmd = 40`, 144 bytes).
/// Stock 580.178.04 `NvKmsPermissionsType`: `1 = FLIPPING`, `2 = MODESET`, `3 = SUB_OWNER`.
pub const fn validate_grant_permissions(
    address: u64,
    size: u32,
    device_handle: u32,
    fd: i32,
    perm_type: u32,
) -> Result<(), i32> {
    if check_addr_and_size(address, size, 144).is_err()
        || device_handle == 0
        || fd < 0
        || perm_type == 0
        || perm_type > 3
    {
        return Err(EINVAL);
    }
    Ok(())
}

/// Validates `NVKMS_IOCTL_ACQUIRE_PERMISSIONS` (`cmd = 41`, 140 bytes).
pub const fn validate_acquire_permissions(
    address: u64,
    size: u32,
    device_handle: u32,
    fd: i32,
) -> Result<(), i32> {
    if check_addr_and_size(address, size, 140).is_err() || device_handle == 0 || fd < 0 {
        return Err(EINVAL);
    }
    Ok(())
}

/// Validates `NVKMS_IOCTL_REVOKE_PERMISSIONS` (`cmd = 42`, 144 bytes).
/// Stock 580.178.04 `nvkms-api.h`: `typeMask == 0` selects explicit `NvKmsPermissions` record
/// revocation; non-zero `typeMask` valid bits are `(1<<1)|(1<<2)|(1<<3) = 0x0e`.
pub const fn validate_revoke_permissions(
    address: u64,
    size: u32,
    device_handle: u32,
    type_mask: u32,
) -> Result<(), i32> {
    if check_addr_and_size(address, size, 144).is_err()
        || device_handle == 0
        || (type_mask & !0x0e) != 0
    {
        return Err(EINVAL);
    }
    Ok(())
}

/// Validates `NVKMS_IOCTL_QUERY_DPY_CRC32` (`cmd = 43`, 36 bytes).
/// Stock 580.178.04 `_nv000711kms`: `+0x08` is `head` (`0..=3`), not `dpyId`.
pub const fn validate_query_dpy_crc32(
    address: u64,
    size: u32,
    device_handle: u32,
    disp_handle: u32,
    head: u32,
) -> Result<(), i32> {
    if check_addr_and_size(address, size, 36).is_err()
        || device_handle == 0
        || disp_handle == 0
        || head >= 4
    {
        return Err(EINVAL);
    }
    Ok(())
}

/// Validates `NVKMS_IOCTL_JOIN_SWAP_GROUP` (`cmd = 48`, 2,568 bytes).
pub const fn validate_join_swap_group(
    address: u64,
    size: u32,
    device_handle: u32,
    swap_group_handle: u32,
) -> Result<(), i32> {
    if check_addr_and_size(address, size, 2568).is_err()
        || device_handle == 0
        || swap_group_handle == 0
    {
        return Err(EINVAL);
    }
    Ok(())
}

/// Validates `NVKMS_IOCTL_LEAVE_SWAP_GROUP` (`cmd = 49`, 1,032 bytes).
pub const fn validate_leave_swap_group(
    address: u64,
    size: u32,
    device_handle: u32,
    swap_group_handle: u32,
) -> Result<(), i32> {
    if check_addr_and_size(address, size, 1032).is_err()
        || device_handle == 0
        || swap_group_handle == 0
    {
        return Err(EINVAL);
    }
    Ok(())
}

/// Validates `NVKMS_IOCTL_SET_SWAP_GROUP_CLIP_LIST` (`cmd = 50`, 32 bytes).
pub const fn validate_set_swap_group_clip_list(
    address: u64,
    size: u32,
    device_handle: u32,
    swap_group_handle: u32,
    n_clip_rects: u32,
) -> Result<(), i32> {
    if check_addr_and_size(address, size, 32).is_err()
        || device_handle == 0
        || swap_group_handle == 0
        || n_clip_rects > MAX_SWAP_GROUP_CLIP_RECTS
    {
        return Err(EINVAL);
    }
    Ok(())
}

/// Validates `NVKMS_IOCTL_ENABLE_VBLANK_SYNC_OBJECT` (`cmd = 56`, 12 bytes).
pub const fn validate_enable_vblank_sync_object(
    address: u64,
    size: u32,
    device_handle: u32,
    disp_handle: u32,
    head: u32,
) -> Result<(), i32> {
    if check_addr_and_size(address, size, 12).is_err()
        || device_handle == 0
        || disp_handle == 0
        || head >= MAX_HEADS_PER_DISP
    {
        return Err(EINVAL);
    }
    Ok(())
}

/// Validates `NVKMS_IOCTL_DISABLE_VBLANK_SYNC_OBJECT` (`cmd = 57`, 20 bytes).
pub const fn validate_disable_vblank_sync_object(
    address: u64,
    size: u32,
    device_handle: u32,
    disp_handle: u32,
    head: u32,
) -> Result<(), i32> {
    if check_addr_and_size(address, size, 20).is_err()
        || device_handle == 0
        || disp_handle == 0
        || head >= MAX_HEADS_PER_DISP
    {
        return Err(EINVAL);
    }
    Ok(())
}

/// Validates `NVKMS_IOCTL_NOTIFY_VBLANK` (`cmd = 58`, 20 bytes).
pub const fn validate_notify_vblank(
    address: u64,
    size: u32,
    device_handle: u32,
    disp_handle: u32,
    head: u32,
) -> Result<(), i32> {
    if check_addr_and_size(address, size, 20).is_err()
        || device_handle == 0
        || disp_handle == 0
        || head >= MAX_HEADS_PER_DISP
    {
        return Err(EINVAL);
    }
    Ok(())
}

/// Validates `NVKMS_IOCTL_QUERY_CONNECTOR_STATIC_DATA` (`cmd = 3`, 44 bytes).
pub const fn validate_query_connector_static_data(
    address: u64,
    size: u32,
    device_handle: u32,
    disp_handle: u32,
    connector_handle: u32,
) -> Result<(), i32> {
    if check_addr_and_size(address, size, 44).is_err()
        || device_handle == 0
        || disp_handle == 0
        || connector_handle == 0
    {
        return Err(EINVAL);
    }
    Ok(())
}

/// Validates `NVKMS_IOCTL_QUERY_CONNECTOR_DYNAMIC_DATA` (`cmd = 4`, 20 bytes).
pub const fn validate_query_connector_dynamic_data(
    address: u64,
    size: u32,
    device_handle: u32,
    disp_handle: u32,
    connector_handle: u32,
) -> Result<(), i32> {
    if check_addr_and_size(address, size, 20).is_err()
        || device_handle == 0
        || disp_handle == 0
        || connector_handle == 0
    {
        return Err(EINVAL);
    }
    Ok(())
}

/// Validates `NVKMS_IOCTL_QUERY_DPY_STATIC_DATA` (`cmd = 5`, 92 bytes).
pub const fn validate_query_dpy_static_data(
    address: u64,
    size: u32,
    device_handle: u32,
    disp_handle: u32,
    dpy_id: u32,
) -> Result<(), i32> {
    if check_addr_and_size(address, size, 92).is_err()
        || device_handle == 0
        || disp_handle == 0
        || dpy_id == 0
    {
        return Err(EINVAL);
    }
    Ok(())
}

/// Validates `NVKMS_IOCTL_QUERY_DPY_DYNAMIC_DATA` (`cmd = 6`, 37,160 bytes).
pub const fn validate_query_dpy_dynamic_data(
    address: u64,
    size: u32,
    device_handle: u32,
    disp_handle: u32,
    dpy_id: u32,
) -> Result<(), i32> {
    if check_addr_and_size(address, size, 37_160).is_err()
        || device_handle == 0
        || disp_handle == 0
        || dpy_id == 0
    {
        return Err(EINVAL);
    }
    Ok(())
}

/// Validates `NVKMS_IOCTL_VALIDATE_MODE_INDEX` (`cmd = 7`, 720 bytes).
pub const fn validate_mode_index(
    address: u64,
    size: u32,
    device_handle: u32,
    disp_handle: u32,
    dpy_id: u32,
) -> Result<(), i32> {
    if check_addr_and_size(address, size, 720).is_err()
        || device_handle == 0
        || disp_handle == 0
        || dpy_id == 0
    {
        return Err(EINVAL);
    }
    Ok(())
}

/// Validates `NVKMS_IOCTL_VALIDATE_MODE` (`cmd = 8`, 640 bytes).
pub const fn validate_mode(
    address: u64,
    size: u32,
    device_handle: u32,
    disp_handle: u32,
    dpy_id: u32,
) -> Result<(), i32> {
    if check_addr_and_size(address, size, 640).is_err()
        || device_handle == 0
        || disp_handle == 0
        || dpy_id == 0
    {
        return Err(EINVAL);
    }
    Ok(())
}

/// Validates `NVKMS_IOCTL_SET_MODE` (`cmd = 9`, 171,936 bytes).
pub const fn validate_set_mode(
    address: u64,
    size: u32,
    device_handle: u32,
    requested_disps_bitmask: u32,
) -> Result<(), i32> {
    if check_addr_and_size(address, size, 171_936).is_err()
        || device_handle == 0
        || requested_disps_bitmask == 0
    {
        return Err(EINVAL);
    }
    Ok(())
}

/// Validates `NVKMS_IOCTL_FLIP` (`cmd = 15`, 3,112 bytes).
pub const fn validate_flip(
    address: u64,
    size: u32,
    device_handle: u32,
    disp_handle: u32,
) -> Result<(), i32> {
    if check_addr_and_size(address, size, 3_112).is_err() || device_handle == 0 || disp_handle == 0
    {
        return Err(EINVAL);
    }
    Ok(())
}

/// Validates exact 580.178.04 `NVKMS_IOCTL_FLIP` (`cmd = 15`, 3,112 bytes, REA `_nv000399kms`):
/// `+0x00 deviceHandle`, `+0x08 pFlipHead`, `+0x10 numFlipHeads`, `+0x14 commit`.
pub const fn validate_flip_580(
    address: u64,
    size: u32,
    device_handle: u32,
    p_flip_head: u64,
    num_flip_heads: u32,
) -> Result<(), i32> {
    if check_addr_and_size(address, size, 3_112).is_err()
        || device_handle == 0
        || p_flip_head == 0
        || num_flip_heads == 0
        || num_flip_heads > (MAX_HEADS_PER_DISP * 8)
    {
        return Err(EINVAL);
    }
    Ok(())
}

/// Validates `NVKMS_IOCTL_SET_DPY_ATTRIBUTE` (`cmd = 22`, 32 bytes).
pub const fn validate_set_dpy_attribute(
    address: u64,
    size: u32,
    device_handle: u32,
    disp_handle: u32,
    dpy_id: u32,
) -> Result<(), i32> {
    if check_addr_and_size(address, size, 32).is_err()
        || device_handle == 0
        || disp_handle == 0
        || dpy_id == 0
    {
        return Err(EINVAL);
    }
    Ok(())
}

/// Validates `NVKMS_IOCTL_GET_DPY_ATTRIBUTE` (`cmd = 23`, 24 bytes).
pub const fn validate_get_dpy_attribute(
    address: u64,
    size: u32,
    device_handle: u32,
    disp_handle: u32,
    dpy_id: u32,
) -> Result<(), i32> {
    if check_addr_and_size(address, size, 24).is_err()
        || device_handle == 0
        || disp_handle == 0
        || dpy_id == 0
    {
        return Err(EINVAL);
    }
    Ok(())
}

/// Validates `NVKMS_IOCTL_GET_DPY_ATTRIBUTE_VALID_VALUES` (`cmd = 24`, 40 bytes).
pub const fn validate_get_dpy_attribute_valid_values(
    address: u64,
    size: u32,
    device_handle: u32,
    disp_handle: u32,
    dpy_id: u32,
) -> Result<(), i32> {
    if check_addr_and_size(address, size, 40).is_err()
        || device_handle == 0
        || disp_handle == 0
        || dpy_id == 0
    {
        return Err(EINVAL);
    }
    Ok(())
}

/// Validates `NVKMS_IOCTL_SET_DISP_ATTRIBUTE` (`cmd = 25`, 32 bytes).
pub const fn validate_set_disp_attribute(
    address: u64,
    size: u32,
    device_handle: u32,
    disp_handle: u32,
) -> Result<(), i32> {
    if check_addr_and_size(address, size, 32).is_err() || device_handle == 0 || disp_handle == 0 {
        return Err(EINVAL);
    }
    Ok(())
}

/// Validates `NVKMS_IOCTL_GET_DISP_ATTRIBUTE` (`cmd = 26`, 24 bytes).
pub const fn validate_get_disp_attribute(
    address: u64,
    size: u32,
    device_handle: u32,
    disp_handle: u32,
) -> Result<(), i32> {
    if check_addr_and_size(address, size, 24).is_err() || device_handle == 0 || disp_handle == 0 {
        return Err(EINVAL);
    }
    Ok(())
}

/// Validates `NVKMS_IOCTL_GET_DISP_ATTRIBUTE_VALID_VALUES` (`cmd = 27`, 40 bytes).
pub const fn validate_get_disp_attribute_valid_values(
    address: u64,
    size: u32,
    device_handle: u32,
    disp_handle: u32,
) -> Result<(), i32> {
    if check_addr_and_size(address, size, 40).is_err() || device_handle == 0 || disp_handle == 0 {
        return Err(EINVAL);
    }
    Ok(())
}

/// Validates `NVKMS_IOCTL_SET_FRAMELOCK_ATTRIBUTE` (`cmd = 29`, 24 bytes).
pub const fn validate_set_framelock_attribute(
    address: u64,
    size: u32,
    framelock_handle: u32,
) -> Result<(), i32> {
    if check_addr_and_size(address, size, 24).is_err() || framelock_handle == 0 {
        return Err(EINVAL);
    }
    Ok(())
}

/// Validates `NVKMS_IOCTL_GET_FRAMELOCK_ATTRIBUTE` (`cmd = 30`, 16 bytes).
pub const fn validate_get_framelock_attribute(
    address: u64,
    size: u32,
    framelock_handle: u32,
) -> Result<(), i32> {
    if check_addr_and_size(address, size, 16).is_err() || framelock_handle == 0 {
        return Err(EINVAL);
    }
    Ok(())
}

/// Validates `NVKMS_IOCTL_GET_FRAMELOCK_ATTRIBUTE_VALID_VALUES` (`cmd = 31`, 32 bytes).
pub const fn validate_get_framelock_attribute_valid_values(
    address: u64,
    size: u32,
    framelock_handle: u32,
) -> Result<(), i32> {
    if check_addr_and_size(address, size, 32).is_err() || framelock_handle == 0 {
        return Err(EINVAL);
    }
    Ok(())
}

/// Validates `NVKMS_IOCTL_CLEAR_UNICAST_EVENT` (`cmd = 34`, 8 bytes).
pub const fn validate_clear_unicast_event(
    address: u64,
    size: u32,
    event_fd: i32,
) -> Result<(), i32> {
    if check_addr_and_size(address, size, 8).is_err() || event_fd < 0 {
        return Err(EINVAL);
    }
    Ok(())
}

/// Validates `NVKMS_IOCTL_GET_3DVISION_DONGLE_PARAM_BYTES` (`cmd = 35`, 32 bytes).
pub const fn validate_get_3dvision_dongle_param_bytes(
    address: u64,
    size: u32,
    device_handle: u32,
    disp_handle: u32,
) -> Result<(), i32> {
    if check_addr_and_size(address, size, 32).is_err() || device_handle == 0 || disp_handle == 0 {
        return Err(EINVAL);
    }
    Ok(())
}

/// Validates `NVKMS_IOCTL_SET_3DVISION_AEGIS_PARAMS` (`cmd = 36`, 24 bytes).
pub const fn validate_set_3dvision_aegis_params(
    address: u64,
    size: u32,
    device_handle: u32,
    disp_handle: u32,
) -> Result<(), i32> {
    if check_addr_and_size(address, size, 24).is_err() || device_handle == 0 || disp_handle == 0 {
        return Err(EINVAL);
    }
    Ok(())
}

/// Validates `NVKMS_IOCTL_SET_LAYER_POSITION` (`cmd = 37`, 1,196 bytes).
pub const fn validate_set_layer_position(
    address: u64,
    size: u32,
    device_handle: u32,
    disp_handle: u32,
    head: u32,
) -> Result<(), i32> {
    if check_addr_and_size(address, size, 1_196).is_err()
        || device_handle == 0
        || disp_handle == 0
        || head >= MAX_HEADS_PER_DISP
    {
        return Err(EINVAL);
    }
    Ok(())
}

/// Validates `NVKMS_IOCTL_REGISTER_DEFERRED_REQUEST_FIFO` (`cmd = 44`, 12 bytes).
pub const fn validate_register_deferred_request_fifo(
    address: u64,
    size: u32,
    device_handle: u32,
    surface_handle: u32,
) -> Result<(), i32> {
    if check_addr_and_size(address, size, 12).is_err() || device_handle == 0 || surface_handle == 0
    {
        return Err(EINVAL);
    }
    Ok(())
}

/// Validates `NVKMS_IOCTL_UNREGISTER_DEFERRED_REQUEST_FIFO` (`cmd = 45`, 12 bytes).
pub const fn validate_unregister_deferred_request_fifo(
    address: u64,
    size: u32,
    device_handle: u32,
    fifo_handle: u32,
) -> Result<(), i32> {
    if check_addr_and_size(address, size, 12).is_err() || device_handle == 0 || fifo_handle == 0 {
        return Err(EINVAL);
    }
    Ok(())
}

/// Validates `NVKMS_IOCTL_GRANT_SWAP_GROUP` (`cmd = 51`, 16 bytes).
pub const fn validate_grant_swap_group(
    address: u64,
    size: u32,
    device_handle: u32,
    swap_group_handle: u32,
    fd: i32,
) -> Result<(), i32> {
    if check_addr_and_size(address, size, 16).is_err()
        || device_handle == 0
        || swap_group_handle == 0
        || fd < 0
    {
        return Err(EINVAL);
    }
    Ok(())
}

/// Validates `NVKMS_IOCTL_ACQUIRE_SWAP_GROUP` (`cmd = 52`, 12 bytes).
pub const fn validate_acquire_swap_group(
    address: u64,
    size: u32,
    device_handle: u32,
    fd: i32,
) -> Result<(), i32> {
    if check_addr_and_size(address, size, 12).is_err() || device_handle == 0 || fd < 0 {
        return Err(EINVAL);
    }
    Ok(())
}

/// Validates `NVKMS_IOCTL_RELEASE_SWAP_GROUP` (`cmd = 53`, 12 bytes).
pub const fn validate_release_swap_group(
    address: u64,
    size: u32,
    device_handle: u32,
    swap_group_handle: u32,
) -> Result<(), i32> {
    if check_addr_and_size(address, size, 12).is_err()
        || device_handle == 0
        || swap_group_handle == 0
    {
        return Err(EINVAL);
    }
    Ok(())
}

/// Validates `NVKMS_IOCTL_SWITCH_MUX` (`cmd = 54`, 24 bytes).
pub const fn validate_switch_mux(
    address: u64,
    size: u32,
    device_handle: u32,
    disp_handle: u32,
) -> Result<(), i32> {
    if check_addr_and_size(address, size, 24).is_err() || device_handle == 0 || disp_handle == 0 {
        return Err(EINVAL);
    }
    Ok(())
}

/// Validates `NVKMS_IOCTL_GET_MUX_STATE` (`cmd = 55`, 16 bytes).
pub const fn validate_get_mux_state(
    address: u64,
    size: u32,
    device_handle: u32,
    disp_handle: u32,
) -> Result<(), i32> {
    if check_addr_and_size(address, size, 16).is_err() || device_handle == 0 || disp_handle == 0 {
        return Err(EINVAL);
    }
    Ok(())
}

/// Validates `NVKMS_IOCTL_SET_FLIPLOCK_GROUP` (`cmd = 59`, 20 bytes).
pub const fn validate_set_fliplock_group(
    address: u64,
    size: u32,
    device_handle: u32,
    disp_handle: u32,
    head: u32,
) -> Result<(), i32> {
    if check_addr_and_size(address, size, 20).is_err()
        || device_handle == 0
        || disp_handle == 0
        || head >= MAX_HEADS_PER_DISP
    {
        return Err(EINVAL);
    }
    Ok(())
}

/// Validates `NVKMS_IOCTL_ENABLE_VBLANK_SEM_CONTROL` (`cmd = 60`, 328 bytes).
pub const fn validate_enable_vblank_sem_control(
    address: u64,
    size: u32,
    device_handle: u32,
    disp_handle: u32,
    head: u32,
) -> Result<(), i32> {
    if check_addr_and_size(address, size, 328).is_err()
        || device_handle == 0
        || disp_handle == 0
        || head >= MAX_HEADS_PER_DISP
    {
        return Err(EINVAL);
    }
    Ok(())
}

/// Validates `NVKMS_IOCTL_DISABLE_VBLANK_SEM_CONTROL` (`cmd = 61`, 32 bytes).
pub const fn validate_disable_vblank_sem_control(
    address: u64,
    size: u32,
    device_handle: u32,
    disp_handle: u32,
    head: u32,
) -> Result<(), i32> {
    if check_addr_and_size(address, size, 32).is_err()
        || device_handle == 0
        || disp_handle == 0
        || head >= MAX_HEADS_PER_DISP
    {
        return Err(EINVAL);
    }
    Ok(())
}

/// Validates `NVKMS_IOCTL_ACCEL_VBLANK_SEM_CONTROLS` (`cmd = 62`, 16 bytes).
pub const fn validate_accel_vblank_sem_controls(
    address: u64,
    size: u32,
    device_handle: u32,
    disp_handle: u32,
) -> Result<(), i32> {
    if check_addr_and_size(address, size, 16).is_err() || device_handle == 0 || disp_handle == 0 {
        return Err(EINVAL);
    }
    Ok(())
}

/// Validates `NVKMS_IOCTL_580_CMD_63` (`cmd = 63`, 16 bytes).
pub const fn validate_580_cmd_63(address: u64, size: u32, device_handle: u32) -> Result<(), i32> {
    if check_addr_and_size(address, size, 16).is_err() || device_handle == 0 {
        return Err(EINVAL);
    }
    Ok(())
}

/// Validates `NVKMS_IOCTL_580_CMD_64` (`cmd = 64`, 12 bytes).
pub const fn validate_580_cmd_64(address: u64, size: u32, device_handle: u32) -> Result<(), i32> {
    if check_addr_and_size(address, size, 12).is_err() || device_handle == 0 {
        return Err(EINVAL);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stock_580_nvkms_param_sizes_match_binary_table() {
        assert_eq!(NVKMS_PARAM_SIZES_580.len(), 66);
        assert_eq!(param_size_580(0), 1512); // ALLOC_DEVICE
        assert_eq!(param_size_580(1), 8); // FREE_DEVICE
        assert_eq!(param_size_580(13), 20); // CHECK_LUT_NOTIFIER (retained in 580.178.04)
        assert_eq!(param_size_580(17), 152); // REGISTER_SURFACE
        assert_eq!(param_size_580(32), 48); // GET_NEXT_EVENT
        assert_eq!(param_size_580(33), 8); // DECLARE_EVENT_INTEREST
        assert_eq!(param_size_580(34), 8); // CLEAR_UNICAST_EVENT
        assert_eq!(param_size_580(38), 8); // GRAB_OWNERSHIP
        assert_eq!(param_size_580(39), 8); // RELEASE_OWNERSHIP
        assert_eq!(param_size_580(46), 40); // ALLOC_SWAP_GROUP (8 head masks + reply@36)
        assert_eq!(param_size_580(47), 12); // FREE_SWAP_GROUP
        assert_eq!(param_size_580(65), 8); // FRAMEBUFFER_CONSOLE_DISABLED
        assert_eq!(param_size_580(66), 0); // out of range
    }

    #[test]
    fn test_alloc_device() {
        assert_eq!(validate_alloc_device(0, 1512, 0, 0), Err(EINVAL));
        assert_eq!(validate_alloc_device(0x1000, 100, 0, 0), Err(EINVAL));
        assert_eq!(validate_alloc_device(0x1000, 1512, 32, 0), Err(EINVAL));
        assert_eq!(validate_alloc_device(0x1000, 1512, 0, 1), Err(EINVAL));
        assert_eq!(validate_alloc_device(0x1000, 1512, 0, 0), Ok(()));
    }

    #[test]
    fn test_declare_event_interest() {
        assert_eq!(validate_event_interest(0x1000, 8, 0), Ok(()));
        assert_eq!(validate_event_interest(0x1000, 8, 1), Err(EOPNOTSUPP));
        assert_eq!(validate_event_interest(0x1000, 12, 0), Err(EINVAL));
    }

    #[test]
    fn test_alloc_swap_group() {
        let zero_masks = [0u32; 8];
        let mut nonzero = [0u32; 8];
        nonzero[0] = 1;
        assert_eq!(validate_alloc_swap_group(0x1000, 40, &zero_masks), Ok(()));
        assert_eq!(
            validate_alloc_swap_group(0x1000, 12, &zero_masks),
            Err(EINVAL)
        );
        assert_eq!(validate_alloc_swap_group(0x1000, 40, &nonzero), Err(EINVAL));
    }

    #[test]
    fn test_fbcon_disabled_userspace() {
        assert_eq!(
            validate_fbcon_disabled_userspace(0x1000, 8, false),
            Err(EINVAL)
        );
        assert_eq!(
            validate_fbcon_disabled_userspace(0x1000, 8, true),
            Err(EPERM)
        );
    }

    #[test]
    fn test_free_device() {
        assert_eq!(validate_free_device(0, 8, 1), Err(EINVAL));
        assert_eq!(validate_free_device(0x1000, 2, 1), Err(EINVAL));
        assert_eq!(validate_free_device(0x1000, 8, 0), Err(EINVAL));
        assert_eq!(validate_free_device(0x1000, 8, 1), Ok(()));
    }

    #[test]
    fn test_query_disp() {
        assert_eq!(validate_query_disp(0, 172, true, 1, 1), Err(EINVAL));
        assert_eq!(validate_query_disp(0x1000, 168, true, 1, 1), Err(EINVAL));
        assert_eq!(validate_query_disp(0x1000, 172, false, 1, 1), Err(EINVAL));
        assert_eq!(validate_query_disp(0x1000, 172, true, 0, 1), Err(EINVAL));
        assert_eq!(validate_query_disp(0x1000, 172, true, 1, 0), Err(EINVAL));
        assert_eq!(validate_query_disp(0x1000, 172, true, 2, 1), Err(EINVAL));
        assert_eq!(validate_query_disp(0x1000, 172, true, 1, 1), Ok(()));
    }

    #[test]
    fn test_query_framelock() {
        assert_eq!(validate_query_framelock(0, 20, 1, 1), Err(EINVAL));
        assert_eq!(validate_query_framelock(0x1000, 16, 1, 1), Err(EINVAL));
        assert_eq!(validate_query_framelock(0x1000, 20, 0, 1), Err(EINVAL));
        assert_eq!(validate_query_framelock(0x1000, 20, 1, 0), Err(EINVAL));
        assert_eq!(validate_query_framelock(0x1000, 20, 1, 1), Ok(()));
    }

    #[test]
    fn test_get_next_event() {
        assert_eq!(validate_get_next_event(0, 48), Err(EINVAL));
        assert_eq!(validate_get_next_event(0x1000, 40), Err(EINVAL));
        assert_eq!(validate_get_next_event(0x1000, 48), Ok(()));
    }

    #[test]
    fn test_free_swap_group() {
        assert_eq!(validate_free_swap_group(0, 12, 1, 1), Err(EINVAL));
        assert_eq!(validate_free_swap_group(0x1000, 40, 1, 1), Err(EINVAL));
        assert_eq!(validate_free_swap_group(0x1000, 12, 0, 1), Err(EINVAL));
        assert_eq!(validate_free_swap_group(0x1000, 12, 1, 0), Err(EINVAL));
        assert_eq!(validate_free_swap_group(0x1000, 12, 1, 2), Ok(()));
    }

    #[test]
    fn test_grab_ownership() {
        let mut tbl = OwnershipTable::new();
        assert_eq!(tbl.grab(32, 1, 1), Err(EINVAL));
        assert_eq!(tbl.grab(0, 1, 0), Err(EINVAL));
        assert_eq!(tbl.grab(0, 1, 1), Ok(()));
        assert!(tbl.is_owner(0, 1, 1));
        assert_eq!(tbl.grab(0, 1, 1), Ok(()));
        assert_eq!(tbl.grab(0, 2, 1), Err(EBUSY));
    }

    #[test]
    fn test_release_ownership() {
        let mut tbl = OwnershipTable::new();
        assert_eq!(tbl.grab(0, 1, 1), Ok(()));
        assert_eq!(tbl.release(0, 2, 1), Err(EPERM));
        assert!(tbl.is_owner(0, 1, 1));
        assert_eq!(tbl.release(0, 1, 1), Ok(()));
        assert!(!tbl.is_owner(0, 1, 1));
        assert_eq!(tbl.grab(0, 2, 7), Ok(()));
        tbl.release_device(2, 7);
        assert!(!tbl.is_owner(0, 2, 7));
        assert_eq!(tbl.grab(0, 2, 9), Ok(()));
        tbl.release_all_for_file(2);
        assert!(!tbl.is_owner(0, 2, 9));
    }

    #[test]
    fn test_register_surface() {
        let mut reg = SurfaceRegistry::new();
        // Reject use_fd == false, bad alignment, bad pitch, bad format, undersized extent
        assert_eq!(
            reg.register(1, 10, 0, false, 3, 0, 256, 16384, 64, 64, 1, 4),
            Err(EINVAL)
        );
        assert_eq!(
            reg.register(1, 10, 0, true, 3, 512, 256, 16384, 64, 64, 1, 4),
            Err(EINVAL)
        );
        assert_eq!(
            reg.register(1, 10, 0, true, 3, 0, 128, 16384, 64, 64, 1, 4),
            Err(EINVAL)
        );
        assert_eq!(
            reg.register(1, 10, 0, true, 3, 0, 256, 16384, 64, 64, 1, 0xffff_ffff),
            Err(EINVAL)
        );
        // Pitch=256 * height=64 = 16384 > 4096 -> must fail
        assert_eq!(
            reg.register(1, 10, 0, true, 3, 0, 256, 4096, 64, 64, 1, 4),
            Err(EINVAL)
        );
        // Multi-plane format 19 (Y8___U8V8_N420) must be rejected until multi-plane is wired
        assert_eq!(
            reg.register(1, 10, 0, true, 3, 0, 256, 16384, 64, 64, 1, 19),
            Err(EOPNOTSUPP)
        );
        // Width 256 * 4 Bpp = 1024 B/row; pitch=4 blocks (256 B) is too narrow -> must fail
        assert_eq!(
            reg.register(1, 10, 0, true, 4, 1024, 4, 66560, 256, 256, 0, 4),
            Err(EINVAL)
        );
        // Valid pitch (256 B/row * 64 = 16384 B) and block-linear (16 blocks = 1024 B/row * 256 + 1024)
        let h1 = reg
            .register(1, 10, 0, true, 3, 0, 256, 16384, 64, 64, 1, 4)
            .expect("valid pitch surface");
        let h2 = reg
            .register(1, 10, 0, true, 4, 1024, 16, 263168, 256, 256, 0, 4)
            .expect("valid block-linear surface");
        let h3 = reg
            .register(1, 10, 0, true, 5, 0, 4096, 4096, 0, 0, 1, 0)
            .expect("valid 0x0 notifier surface");
        assert_eq!(
            reg.register(1, 10, 0, true, 5, 0, 4096, 4096, 0, 64, 1, 0),
            Err(EINVAL)
        );
        assert_ne!(h1, 0);
        assert_ne!(h2, h1);
        assert_ne!(h3, h2);
    }

    #[test]
    fn test_unregister_surface() {
        let mut reg = SurfaceRegistry::new();
        let h = reg
            .register(1, 10, 0, true, 3, 0, 256, 16384, 64, 64, 1, 4)
            .unwrap();
        // Userspace skipSync=1 is rejected
        assert_eq!(reg.unregister(1, 10, h, true), Err(EINVAL));
        // Wrong file does not unregister owner's surface (no-op success)
        assert_eq!(reg.unregister(2, 10, h, false), Ok(()));
        // Owner can still grant and unregister it
        assert_eq!(reg.grant(1, 10, h, 99), Ok(()));
        assert_eq!(reg.unregister(1, 10, h, false), Ok(()));
        // Repeat unregister on valid device is an idempotent no-op
        assert_eq!(reg.unregister(1, 10, h, false), Ok(()));
    }

    #[test]
    fn test_grant_surface() {
        let mut reg = SurfaceRegistry::new();
        let h = reg
            .register(1, 10, 0, true, 3, 0, 256, 16384, 64, 64, 1, 4)
            .unwrap();
        // Cannot grant to self or twice on same fd
        assert_eq!(reg.grant(1, 10, h, 1), Err(EINVAL));
        assert_eq!(reg.grant(1, 10, h, 99), Ok(()));
        assert_eq!(reg.grant(1, 10, h, 99), Err(EINVAL));
        assert_eq!(reg.grant_target_rm_device_id(99), Some(0));
    }

    #[test]
    fn test_acquire_surface() {
        let mut reg = SurfaceRegistry::new();
        let h = reg
            .register(1, 10, 2, true, 3, 0, 256, 16384, 64, 64, 1, 4)
            .unwrap();
        reg.grant(1, 10, h, 99).unwrap();
        // Wrong rm_device_id fails
        assert_eq!(reg.acquire(2, 20, 0, 99), Err(EINVAL));
        // Matching rm_device_id succeeds
        let ah = reg.acquire(2, 20, 2, 99).expect("valid acquire");
        assert_ne!(ah, 0);
        // After owner unregisters, new acquires fail on the orphaned surface
        reg.unregister(1, 10, h, false).unwrap();
        assert_eq!(reg.acquire(3, 30, 2, 99), Err(EINVAL));
    }

    #[test]
    fn test_release_surface() {
        let mut reg = SurfaceRegistry::new();
        let h = reg
            .register_with_backing(1, 10, 0, true, 3, 0, 256, 16384, 64, 64, 1, 4, 0xdead_beef)
            .unwrap();
        reg.grant(1, 10, h, 99).unwrap();
        let ah = reg.acquire(2, 20, 0, 99).unwrap();
        // Owner unregisters -> orphaned while acquirer + grant hold references; backing NOT reaped yet
        reg.unregister(1, 10, h, false).unwrap();
        assert_eq!(reg.pop_reaped_backing(), 0);
        // Wrong file release is a no-op and does not release file 2's handle
        assert_eq!(reg.release(3, 20, ah), Ok(()));
        assert_eq!(reg.release(2, 20, ah), Ok(()));
        // Grant fd still alive -> backing still retained
        assert_eq!(reg.pop_reaped_backing(), 0);
        // Repeat release on valid device is an idempotent no-op
        assert_eq!(reg.release(2, 20, ah), Ok(()));
        // Closing grant fd drops last reference -> backing reaped now
        reg.release_file(99);
        assert_eq!(reg.pop_reaped_backing(), 0xdead_beef);
        assert_eq!(reg.pop_reaped_backing(), 0);
    }

    #[test]
    fn test_set_cursor_image() {
        assert_eq!(validate_set_cursor_image(0x1000, 52, 1, 1, 0), Ok(()));
        assert_eq!(validate_set_cursor_image(0x1000, 52, 1, 1, 7), Ok(()));
        assert_eq!(validate_set_cursor_image(0, 52, 1, 1, 0), Err(EINVAL));
        assert_eq!(validate_set_cursor_image(0x1000, 48, 1, 1, 0), Err(EINVAL));
        assert_eq!(validate_set_cursor_image(0x1000, 52, 0, 1, 0), Err(EINVAL));
        assert_eq!(validate_set_cursor_image(0x1000, 52, 1, 0, 0), Err(EINVAL));
        assert_eq!(validate_set_cursor_image(0x1000, 52, 1, 1, 8), Err(EINVAL));
    }

    #[test]
    fn test_move_cursor() {
        assert_eq!(validate_move_cursor(0x1000, 20, 1, 1, 0), Ok(()));
        assert_eq!(validate_move_cursor(0x1000, 16, 1, 1, 0), Err(EINVAL));
        assert_eq!(validate_move_cursor(0x1000, 20, 1, 0, 0), Err(EINVAL));
        assert_eq!(validate_move_cursor(0x1000, 20, 1, 1, 8), Err(EINVAL));
    }

    #[test]
    fn test_set_lut() {
        assert_eq!(validate_set_lut(0x1000, 72, 1, 1, 0), Ok(()));
        assert_eq!(validate_set_lut(0x1000, 68, 1, 1, 0), Err(EINVAL));
        assert_eq!(validate_set_lut(0x1000, 72, 0, 1, 0), Err(EINVAL));
        assert_eq!(validate_set_lut(0x1000, 72, 1, 1, 8), Err(EINVAL));
    }

    #[test]
    fn test_check_lut_notifier() {
        assert_eq!(validate_check_lut_notifier(0x1000, 20, 1, 1, 0), Ok(()));
        assert_eq!(
            validate_check_lut_notifier(0x1000, 24, 1, 1, 0),
            Err(EINVAL)
        );
        assert_eq!(
            validate_check_lut_notifier(0x1000, 20, 1, 0, 0),
            Err(EINVAL)
        );
        assert_eq!(
            validate_check_lut_notifier(0x1000, 20, 1, 1, 8),
            Err(EINVAL)
        );
    }

    #[test]
    fn test_idle_base_channel() {
        assert_eq!(validate_idle_base_channel(0x1000, 36, 1), Ok(()));
        assert_eq!(validate_idle_base_channel(0x1000, 32, 1), Err(EINVAL));
        assert_eq!(validate_idle_base_channel(0x1000, 36, 0), Ok(()));
    }

    #[test]
    fn test_declare_dynamic_dpy_interest() {
        assert_eq!(
            validate_declare_dynamic_dpy_interest(0x1000, 20, 1, 1, 1),
            Ok(())
        );
        assert_eq!(
            validate_declare_dynamic_dpy_interest(0x1000, 20, 1, 1, 0),
            Err(EINVAL)
        );
        assert_eq!(
            validate_declare_dynamic_dpy_interest(0x1000, 16, 1, 1, 1),
            Err(EINVAL)
        );
    }

    #[test]
    fn test_grant_permissions() {
        assert_eq!(validate_grant_permissions(0x1000, 144, 1, 3, 1), Ok(()));
        assert_eq!(validate_grant_permissions(0x1000, 144, 1, 3, 3), Ok(()));
        assert_eq!(
            validate_grant_permissions(0x1000, 144, 1, -1, 1),
            Err(EINVAL)
        );
        assert_eq!(
            validate_grant_permissions(0x1000, 144, 1, 3, 0),
            Err(EINVAL)
        );
        assert_eq!(
            validate_grant_permissions(0x1000, 144, 1, 3, 4),
            Err(EINVAL)
        );
        assert_eq!(
            validate_grant_permissions(0x1000, 140, 1, 3, 1),
            Err(EINVAL)
        );
    }

    #[test]
    fn test_acquire_permissions() {
        assert_eq!(validate_acquire_permissions(0x1000, 140, 1, 3), Ok(()));
        assert_eq!(
            validate_acquire_permissions(0x1000, 140, 1, -1),
            Err(EINVAL)
        );
        assert_eq!(validate_acquire_permissions(0x1000, 144, 1, 3), Err(EINVAL));
        assert_eq!(validate_acquire_permissions(0x1000, 140, 0, 3), Err(EINVAL));
    }

    #[test]
    fn test_revoke_permissions() {
        assert_eq!(validate_revoke_permissions(0x1000, 144, 1, 0x02), Ok(()));
        assert_eq!(validate_revoke_permissions(0x1000, 144, 1, 0x0e), Ok(()));
        // typeMask == 0 selects explicit NvKmsPermissions record revocation.
        assert_eq!(validate_revoke_permissions(0x1000, 144, 1, 0), Ok(()));
        assert_eq!(validate_revoke_permissions(0x1000, 144, 1, 1), Err(EINVAL));
        assert_eq!(
            validate_revoke_permissions(0x1000, 144, 1, 0x10),
            Err(EINVAL)
        );
        assert_eq!(
            validate_revoke_permissions(0x1000, 140, 1, 0x02),
            Err(EINVAL)
        );
    }

    #[test]
    fn test_query_dpy_crc32() {
        assert_eq!(validate_query_dpy_crc32(0x1000, 36, 1, 1, 0), Ok(()));
        assert_eq!(validate_query_dpy_crc32(0x1000, 36, 1, 1, 3), Ok(()));
        assert_eq!(validate_query_dpy_crc32(0x1000, 36, 1, 1, 4), Err(EINVAL));
        assert_eq!(validate_query_dpy_crc32(0x1000, 32, 1, 1, 0), Err(EINVAL));
    }

    #[test]
    fn test_join_swap_group() {
        assert_eq!(validate_join_swap_group(0x1000, 2568, 1, 1), Ok(()));
        assert_eq!(validate_join_swap_group(0x1000, 2568, 1, 0), Err(EINVAL));
        assert_eq!(validate_join_swap_group(0x1000, 2560, 1, 1), Err(EINVAL));
    }

    #[test]
    fn test_leave_swap_group() {
        assert_eq!(validate_leave_swap_group(0x1000, 1032, 1, 1), Ok(()));
        assert_eq!(validate_leave_swap_group(0x1000, 1032, 0, 1), Err(EINVAL));
        assert_eq!(validate_leave_swap_group(0x1000, 1024, 1, 1), Err(EINVAL));
    }

    #[test]
    fn test_set_swap_group_clip_list() {
        assert_eq!(
            validate_set_swap_group_clip_list(0x1000, 32, 1, 1, 4),
            Ok(())
        );
        assert_eq!(
            validate_set_swap_group_clip_list(0x1000, 32, 1, 1, 4097),
            Err(EINVAL)
        );
        assert_eq!(
            validate_set_swap_group_clip_list(0x1000, 28, 1, 1, 4),
            Err(EINVAL)
        );
    }

    #[test]
    fn test_enable_vblank_sync_object() {
        assert_eq!(
            validate_enable_vblank_sync_object(0x1000, 12, 1, 1, 0),
            Ok(())
        );
        assert_eq!(
            validate_enable_vblank_sync_object(0x1000, 12, 1, 1, 8),
            Err(EINVAL)
        );
        assert_eq!(
            validate_enable_vblank_sync_object(0x1000, 16, 1, 1, 0),
            Err(EINVAL)
        );
    }

    #[test]
    fn test_disable_vblank_sync_object() {
        assert_eq!(
            validate_disable_vblank_sync_object(0x1000, 20, 1, 1, 0),
            Ok(())
        );
        assert_eq!(
            validate_disable_vblank_sync_object(0x1000, 20, 1, 0, 0),
            Err(EINVAL)
        );
        assert_eq!(
            validate_disable_vblank_sync_object(0x1000, 16, 1, 1, 0),
            Err(EINVAL)
        );
    }

    #[test]
    fn test_notify_vblank() {
        assert_eq!(validate_notify_vblank(0x1000, 20, 1, 1, 0), Ok(()));
        assert_eq!(validate_notify_vblank(0x1000, 20, 0, 1, 0), Err(EINVAL));
        assert_eq!(validate_notify_vblank(0x1000, 20, 1, 1, 8), Err(EINVAL));
        assert_eq!(validate_notify_vblank(0x1000, 16, 1, 1, 0), Err(EINVAL));
    }

    #[test]
    fn test_query_connector_static_data() {
        assert_eq!(
            validate_query_connector_static_data(0x1000, 44, 1, 1, 1),
            Ok(())
        );
        assert_eq!(
            validate_query_connector_static_data(0x1000, 44, 1, 1, 0),
            Err(EINVAL)
        );
        assert_eq!(
            validate_query_connector_static_data(0x1000, 40, 1, 1, 1),
            Err(EINVAL)
        );
    }

    #[test]
    fn test_query_connector_dynamic_data() {
        assert_eq!(
            validate_query_connector_dynamic_data(0x1000, 20, 1, 1, 1),
            Ok(())
        );
        assert_eq!(
            validate_query_connector_dynamic_data(0x1000, 20, 1, 0, 1),
            Err(EINVAL)
        );
    }

    #[test]
    fn test_query_dpy_static_data() {
        assert_eq!(validate_query_dpy_static_data(0x1000, 92, 1, 1, 1), Ok(()));
        assert_eq!(
            validate_query_dpy_static_data(0x1000, 88, 1, 1, 1),
            Err(EINVAL)
        );
    }

    #[test]
    fn test_query_dpy_dynamic_data() {
        assert_eq!(
            validate_query_dpy_dynamic_data(0x1000, 37_160, 1, 1, 1),
            Ok(())
        );
        assert_eq!(
            validate_query_dpy_dynamic_data(0x1000, 37_156, 1, 1, 1),
            Err(EINVAL)
        );
    }

    #[test]
    fn test_validate_mode_index() {
        assert_eq!(validate_mode_index(0x1000, 720, 1, 1, 1), Ok(()));
        assert_eq!(validate_mode_index(0x1000, 716, 1, 1, 1), Err(EINVAL));
    }

    #[test]
    fn test_validate_mode() {
        assert_eq!(validate_mode(0x1000, 640, 1, 1, 1), Ok(()));
        assert_eq!(validate_mode(0x1000, 636, 1, 1, 1), Err(EINVAL));
    }

    #[test]
    fn test_set_mode() {
        assert_eq!(validate_set_mode(0x1000, 171_936, 1, 1), Ok(()));
        assert_eq!(validate_set_mode(0x1000, 171_936, 1, 0), Err(EINVAL));
        assert_eq!(validate_set_mode(0x1000, 171_932, 1, 1), Err(EINVAL));
    }

    #[test]
    fn test_flip() {
        assert_eq!(validate_flip(0x1000, 3_112, 1, 1), Ok(()));
        assert_eq!(validate_flip(0x1000, 3_112, 1, 0), Err(EINVAL));
        assert_eq!(validate_flip(0x1000, 3_108, 1, 1), Err(EINVAL));
    }

    #[test]
    fn test_set_dpy_attribute() {
        assert_eq!(validate_set_dpy_attribute(0x1000, 32, 1, 1, 1), Ok(()));
        assert_eq!(validate_set_dpy_attribute(0x1000, 28, 1, 1, 1), Err(EINVAL));
    }

    #[test]
    fn test_get_dpy_attribute() {
        assert_eq!(validate_get_dpy_attribute(0x1000, 24, 1, 1, 1), Ok(()));
        assert_eq!(validate_get_dpy_attribute(0x1000, 20, 1, 1, 1), Err(EINVAL));
    }

    #[test]
    fn test_get_dpy_attribute_valid_values() {
        assert_eq!(
            validate_get_dpy_attribute_valid_values(0x1000, 40, 1, 1, 1),
            Ok(())
        );
        assert_eq!(
            validate_get_dpy_attribute_valid_values(0x1000, 36, 1, 1, 1),
            Err(EINVAL)
        );
    }

    #[test]
    fn test_set_disp_attribute() {
        assert_eq!(validate_set_disp_attribute(0x1000, 32, 1, 1), Ok(()));
        assert_eq!(validate_set_disp_attribute(0x1000, 28, 1, 1), Err(EINVAL));
    }

    #[test]
    fn test_get_disp_attribute() {
        assert_eq!(validate_get_disp_attribute(0x1000, 24, 1, 1), Ok(()));
        assert_eq!(validate_get_disp_attribute(0x1000, 20, 1, 1), Err(EINVAL));
    }

    #[test]
    fn test_get_disp_attribute_valid_values() {
        assert_eq!(
            validate_get_disp_attribute_valid_values(0x1000, 40, 1, 1),
            Ok(())
        );
        assert_eq!(
            validate_get_disp_attribute_valid_values(0x1000, 36, 1, 1),
            Err(EINVAL)
        );
    }

    #[test]
    fn test_set_framelock_attribute() {
        assert_eq!(validate_set_framelock_attribute(0x1000, 24, 1), Ok(()));
        assert_eq!(validate_set_framelock_attribute(0x1000, 24, 0), Err(EINVAL));
    }

    #[test]
    fn test_get_framelock_attribute() {
        assert_eq!(validate_get_framelock_attribute(0x1000, 16, 1), Ok(()));
        assert_eq!(validate_get_framelock_attribute(0x1000, 16, 0), Err(EINVAL));
    }

    #[test]
    fn test_get_framelock_attribute_valid_values() {
        assert_eq!(
            validate_get_framelock_attribute_valid_values(0x1000, 32, 1),
            Ok(())
        );
        assert_eq!(
            validate_get_framelock_attribute_valid_values(0x1000, 32, 0),
            Err(EINVAL)
        );
    }

    #[test]
    fn test_clear_unicast_event() {
        assert_eq!(validate_clear_unicast_event(0x1000, 8, 3), Ok(()));
        assert_eq!(validate_clear_unicast_event(0x1000, 8, -1), Err(EINVAL));
        assert_eq!(validate_clear_unicast_event(0x1000, 4, 3), Err(EINVAL));
    }

    #[test]
    fn test_get_3dvision_dongle_param_bytes() {
        assert_eq!(
            validate_get_3dvision_dongle_param_bytes(0x1000, 32, 1, 1),
            Ok(())
        );
        assert_eq!(
            validate_get_3dvision_dongle_param_bytes(0x1000, 28, 1, 1),
            Err(EINVAL)
        );
    }

    #[test]
    fn test_set_3dvision_aegis_params() {
        assert_eq!(validate_set_3dvision_aegis_params(0x1000, 24, 1, 1), Ok(()));
        assert_eq!(
            validate_set_3dvision_aegis_params(0x1000, 20, 1, 1),
            Err(EINVAL)
        );
    }

    #[test]
    fn test_set_layer_position() {
        assert_eq!(validate_set_layer_position(0x1000, 1_196, 1, 1, 0), Ok(()));
        assert_eq!(
            validate_set_layer_position(0x1000, 1_196, 1, 1, 8),
            Err(EINVAL)
        );
    }

    #[test]
    fn test_register_deferred_request_fifo() {
        assert_eq!(
            validate_register_deferred_request_fifo(0x1000, 12, 1, 1),
            Ok(())
        );
        assert_eq!(
            validate_register_deferred_request_fifo(0x1000, 12, 1, 0),
            Err(EINVAL)
        );
    }

    #[test]
    fn test_unregister_deferred_request_fifo() {
        assert_eq!(
            validate_unregister_deferred_request_fifo(0x1000, 12, 1, 1),
            Ok(())
        );
        assert_eq!(
            validate_unregister_deferred_request_fifo(0x1000, 12, 0, 1),
            Err(EINVAL)
        );
    }

    #[test]
    fn test_grant_swap_group() {
        assert_eq!(validate_grant_swap_group(0x1000, 16, 1, 1, 3), Ok(()));
        assert_eq!(validate_grant_swap_group(0x1000, 16, 1, 1, -1), Err(EINVAL));
    }

    #[test]
    fn test_acquire_swap_group() {
        assert_eq!(validate_acquire_swap_group(0x1000, 12, 1, 3), Ok(()));
        assert_eq!(validate_acquire_swap_group(0x1000, 12, 1, -1), Err(EINVAL));
    }

    #[test]
    fn test_release_swap_group() {
        assert_eq!(validate_release_swap_group(0x1000, 12, 1, 1), Ok(()));
        assert_eq!(validate_release_swap_group(0x1000, 12, 1, 0), Err(EINVAL));
    }

    #[test]
    fn test_switch_mux() {
        assert_eq!(validate_switch_mux(0x1000, 24, 1, 1), Ok(()));
        assert_eq!(validate_switch_mux(0x1000, 20, 1, 1), Err(EINVAL));
    }

    #[test]
    fn test_get_mux_state() {
        assert_eq!(validate_get_mux_state(0x1000, 16, 1, 1), Ok(()));
        assert_eq!(validate_get_mux_state(0x1000, 12, 1, 1), Err(EINVAL));
    }

    #[test]
    fn test_set_fliplock_group() {
        assert_eq!(validate_set_fliplock_group(0x1000, 20, 1, 1, 0), Ok(()));
        assert_eq!(
            validate_set_fliplock_group(0x1000, 20, 1, 1, 8),
            Err(EINVAL)
        );
    }

    #[test]
    fn test_enable_vblank_sem_control() {
        assert_eq!(
            validate_enable_vblank_sem_control(0x1000, 328, 1, 1, 0),
            Ok(())
        );
        assert_eq!(
            validate_enable_vblank_sem_control(0x1000, 324, 1, 1, 0),
            Err(EINVAL)
        );
    }

    #[test]
    fn test_disable_vblank_sem_control() {
        assert_eq!(
            validate_disable_vblank_sem_control(0x1000, 32, 1, 1, 0),
            Ok(())
        );
        assert_eq!(
            validate_disable_vblank_sem_control(0x1000, 28, 1, 1, 0),
            Err(EINVAL)
        );
    }

    #[test]
    fn test_accel_vblank_sem_controls() {
        assert_eq!(validate_accel_vblank_sem_controls(0x1000, 16, 1, 1), Ok(()));
        assert_eq!(
            validate_accel_vblank_sem_controls(0x1000, 12, 1, 1),
            Err(EINVAL)
        );
    }

    #[test]
    fn test_580_cmd_63() {
        assert_eq!(validate_580_cmd_63(0x1000, 16, 1), Ok(()));
        assert_eq!(validate_580_cmd_63(0x1000, 16, 0), Err(EINVAL));
    }

    #[test]
    fn test_580_cmd_64() {
        assert_eq!(validate_580_cmd_64(0x1000, 12, 1), Ok(()));
        assert_eq!(validate_580_cmd_64(0x1000, 12, 0), Err(EINVAL));
    }
}
