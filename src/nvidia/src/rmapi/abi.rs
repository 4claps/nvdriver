//! The userspace RM API the driver presents: 580.178.04 (default) or that of a GMCAPI-generation release
//! (615.71.09 and later), whose data comes from the active driver profile (`crate::profile`; module parameter
//! `ga10x_gsp_rm=<release>|<major>|auto`, where that release's GSP-RM runs and its userspace is installed).
//!
//! What differs between the two, as far as the RM API escape surface goes:
//!
//! * the control tables (the profile's `tables`: exported methods, NVOC ancestry, resource list), decoded from
//!   the release's open-kernel flavor `nv-kernel.o_binary` (the stock driver on the RTX 4090) by
//!   `tools/decode_rmapi_tables.py`, the decoder that reproduces the 580.178.04 dossier exactly;
//! * GSS-legacy commands (bit 15), which the GMCAPI-generation RM forwards to GSP-RM before any table lookup
//!   ([`gss_legacy`]);
//! * the build identity strings and changelists (the profile's `identity`, `nvBldVer.h`). The stock driver on
//!   the RTX 4090 is the open-kernel flavor, whose `cliresCtrlCmdSystemGetBuildVersionV2_IMPL` stores
//!   `changelistNumber` 0 and `officialChangelistNumber` `NV_LAST_OFFICIAL_CHANGELIST_NUM` (615.71.09:
//!   0x025164fa; a non-buildmeister build, `NV_BUILD_CHANGELIST_NUM` = `NV_BUILD_CL` = 0), and the captured
//!   `0x101` reply carries exactly that [O]; the proprietary flavor stores the official changelist in both, as
//!   580's `_nv019691rm` does 0x024ae753.
//!
//! The escape parameter blocks (`NVOS*`, `nv_ioctl_*`) are identical in 580 and 615 (`tools/diff_rm_layouts.py
//! --set userspace`).

use crate::resources::{self, ResourceDescriptor};
use crate::rmapi::control_table::{ControlMethod, ANCESTORS, METHODS};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Abi {
    R580,
    /// A GMCAPI-generation release: the active driver profile's interface.
    Gmc,
}

#[cfg(test)]
extern crate std;

#[cfg(test)]
std::thread_local! {
    static THREAD_ABI: core::cell::Cell<Option<Abi>> = const { core::cell::Cell::new(None) };
}

/// Tests only: the interface the calling thread sees (`None`: the global one), so a test can exercise
/// the GMCAPI paths (with the oldest profile, `profile::current`) without touching the global the other tests
/// run under.
#[cfg(test)]
pub fn set_thread_override(abi: Option<Abi>) {
    THREAD_ABI.with(|c| c.set(abi));
}

/// `Gmc` exactly when a driver profile is active.
pub fn current() -> Abi {
    #[cfg(test)]
    if let Some(abi) = THREAD_ABI.with(|c| c.get()) {
        return abi;
    }
    if crate::profile::active().is_some() {
        Abi::Gmc
    } else {
        Abi::R580
    }
}

/// The build identity `0x101` and `0x13e` report.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Identity {
    pub driver_version: &'static [u8],
    pub driver_version_z: &'static [u8],
    pub version: &'static [u8],
    pub version_z: &'static [u8],
    pub branch: &'static [u8],
    pub title: &'static [u8],
    pub title_z: &'static [u8],
    /// `changelistNumber` and `officialChangelistNumber`.
    pub changelist: u32,
    pub official_changelist: u32,
}

pub const IDENTITY_580: Identity = Identity {
    driver_version: crate::rmapi::client::DRIVER_VERSION,
    driver_version_z: crate::rmapi::client::DRIVER_VERSION_Z,
    version: crate::rmapi::client::VERSION,
    version_z: crate::rmapi::client::VERSION_Z,
    branch: crate::rmapi::client::DRIVER_BRANCH,
    title: crate::rmapi::client::TITLE,
    title_z: crate::rmapi::client::TITLE_Z,
    changelist: crate::rmapi::client::CHANGELIST,
    official_changelist: crate::rmapi::client::CHANGELIST,
};

pub fn identity(abi: Abi) -> &'static Identity {
    match abi {
        Abi::R580 => &IDENTITY_580,
        Abi::Gmc => &crate::profile::current().identity,
    }
}

/// The tables of one interface.
pub struct Tables {
    pub methods: &'static [ControlMethod],
    /// Methods the interface's RM has outside `methods`: for 580 the open-RM `DispObject` / `DispCommon`
    /// controls that only the open flavor exports (`server::OPEN_RM_DISP_METHODS`); the 615 table is the open
    /// flavor's own, so nothing.
    pub extra: &'static [ControlMethod],
    pub ancestors: &'static [(u32, &'static [u32])],
    pub resources: &'static [ResourceDescriptor],
}

pub fn tables(abi: Abi) -> Tables {
    match abi {
        Abi::R580 => Tables {
            methods: &METHODS,
            extra: crate::rmapi::server::OPEN_RM_DISP_METHODS,
            ancestors: &ANCESTORS,
            resources: &resources::RESOURCES,
        },
        Abi::Gmc => {
            let t = &crate::profile::current().tables;
            Tables {
                methods: t.methods,
                extra: &[],
                ancestors: t.ancestors,
                resources: t.resources,
            }
        }
    }
}

/// The resource descriptor of an external class in the active interface.
pub fn resource(class: u32) -> Option<&'static ResourceDescriptor> {
    resource_in(current(), class)
}

pub fn resource_in(abi: Abi, class: u32) -> Option<&'static ResourceDescriptor> {
    tables(abi).resources.iter().find(|r| r.class == class)
}

/// `NV2080_CTRL_GR_INFO_MAX_SIZE` (= `NV0080_CTRL_GR_INFO_MAX_SIZE`): the longest GR_GET_INFO list the
/// interface's own handler takes, 0x3a in 580.178.04, the profile's in a GMCAPI release (0x3f in 615.71.09,
/// oracle-checked). The nested copy-in plan takes 0x3f under both: under 580 for R620 userspace, whose list
/// `gsp_route` batches to GSP-RM.
pub fn gr_info_max_size() -> usize {
    gr_info_max_size_in(current())
}

pub fn gr_info_max_size_in(abi: Abi) -> usize {
    match abi {
        Abi::R580 => 0x3a,
        Abi::Gmc => crate::profile::current().layout.rm.gr_info_max_size as usize,
    }
}

/// `NV2080_CTRL_GPU_INFO_MAX_LIST_SIZE`: the longest GPU_GET_INFO list, 0x46 in 580.178.04, the profile's in a
/// GMCAPI release (0x48 in 615.71.09).
pub fn gpu_info_max_list_size() -> usize {
    match current() {
        Abi::R580 => 0x46,
        Abi::Gmc => crate::profile::current().layout.rm.gpu_info_max_list_size as usize,
    }
}

/// Parameter-block size of `NV0073_CTRL_CMD_DP_GET_CAPS` (`0x0073_1369`) under `abi`:
/// `60` B on R580 (`580.178.04` `ctrl0073dp.h:1725-1744`), `64` B on GMCAPI/R620+
/// (`620.73.04` `ctrl0073dp.h:1725-1745`, which inserted `bPollingEnabledForDpMstDetection`
/// and `bIsInternalDpTunnelingSupported` plus 2 B alignment padding before `DSC`).
pub const fn dp_get_caps_param_size(abi: Abi) -> u32 {
    match abi {
        Abi::R580 => 60,
        Abi::Gmc => 64,
    }
}

/// Parameter-block size of `NV0073_CTRL_CMD_SYSTEM_GET_ACTIVE` (`0x0073_010c`) under `abi`:
/// `16` B on R580 (`580.178.04` `ctrl0073system.h:650-655`), `20` B on GMCAPI/R620+
/// (`620.73.04` `ctrl0073system.h:664-670`, which appended `staleSorIndex`).
pub const fn system_get_active_param_size(abi: Abi) -> u32 {
    match abi {
        Abi::R580 => 16,
        Abi::Gmc => 20,
    }
}

/// The size of the allocation parameter block `NV_ESC_RM_ALLOC` copies in for `class` under the active
/// interface (`serverAllocApiCopyIn`: the class's `allocParamSize`; a required block without a pointer is
/// INVALID_ARGUMENT; an optional one without a pointer is 0 bytes). Under 615 the size comes from the 615
/// resource list (channels 376 bytes, channel groups 28 instead of 368 and 20) and a class 615 does not
/// list is INVALID_CLASS; the rest of the allocation keeps nvdriver's descriptors.
pub fn parameter_size(class: u32, pointer_nonnull: bool) -> Result<u32, nv_rs_abi::NvStatus> {
    parameter_size_in(current(), class, pointer_nonnull)
}

pub fn parameter_size_in(
    abi: Abi,
    class: u32,
    pointer_nonnull: bool,
) -> Result<u32, nv_rs_abi::NvStatus> {
    match abi {
        Abi::R580 => resources::parameter_size(class, pointer_nonnull),
        Abi::Gmc => {
            let desc = resource_in(abi, class).ok_or(nv_rs_abi::NvStatus::INVALID_CLASS)?;
            if desc.required && !pointer_nonnull {
                return Err(nv_rs_abi::NvStatus::INVALID_ARGUMENT);
            }
            Ok(if desc.required || pointer_nonnull {
                desc.parameter_size
            } else {
                0
            })
        }
    }
}

/// `RM_GSS_LEGACY_MASK` / `RM_GSS_LEGACY_MASK_PRIVILEGED` (interface/deprecated/rmapi_deprecated.h).
pub const GSS_LEGACY_MASK: u32 = 0x8000;
pub const GSS_LEGACY_MASK_PRIVILEGED: u32 = 0xc000;
/// `RMAPI_PARAM_COPY_MAX_PARAMS_SIZE` and its privileged variant (inc/kernel/rmapi/param_copy.h).
pub const PARAM_COPY_MAX: u32 = 2 * 1024 * 1024;
pub const PARAM_COPY_MAX_PRIVILEGED: u32 = 32 * 1024 * 1024;

/// A GSS-legacy command under `abi` (THERMAL/PERF/PMGR/CLK-style commands: bit 15 of the command).
/// In the 615.71.09 RM (identical in 620) `_nv04ControlWithSecInfo` asks `RmDeprecatedGetControlHandler`
/// first, which hands every such command to `RmGssLegacyRpcCmd` (rmapi_deprecated_control.c:95-122,
/// entry_points.c:498-504) before any export table is searched: no table entry, no size rule of its own,
/// the block goes to GSP-RM as it is. Stock 580's proprietary RM keeps such commands in its tables, so
/// this rule applies to the 615 interface only.
/// True when `cmd` has both bits of `RM_GSS_LEGACY_MASK_PRIVILEGED` (`0xc000`) set.
/// Stock RM (`RmGssLegacyRpcCmd`, 580.178.04 & 620.73.04) refuses every such command to
/// non-admin callers with `INSUFFICIENT_PERMISSIONS` before export-table lookup.
#[inline]
pub const fn gss_legacy_privileged(cmd: u32) -> bool {
    (cmd & GSS_LEGACY_MASK_PRIVILEGED) == GSS_LEGACY_MASK_PRIVILEGED
}

pub fn gss_legacy(abi: Abi, cmd: u32) -> bool {
    abi == Abi::Gmc && cmd & GSS_LEGACY_MASK != 0
}

/// `RmGssLegacyRpcCmd`'s checks before the forward (rmapi_gss_legacy_control.c, 615.71.09), in its order:
/// a privileged command (bits 15 and 14) needs an administrator (INSUFFICIENT_PERMISSIONS); a size without a
/// pointer or a pointer without a size is INVALID_ARGUMENT; a block larger than the parameter-copy limit
/// (2 MiB, 32 MiB privileged) is INVALID_ARGUMENT.
pub fn gss_legacy_check(
    cmd: u32,
    size: u32,
    pointer_nonnull: bool,
    admin: bool,
) -> Result<(), u32> {
    let privileged = cmd & GSS_LEGACY_MASK_PRIVILEGED == GSS_LEGACY_MASK_PRIVILEGED;
    if privileged && !admin {
        return Err(crate::rmapi::status::INSUFFICIENT_PERMISSIONS.0);
    }
    if (size != 0) != pointer_nonnull {
        return Err(crate::rmapi::status::INVALID_ARGUMENT.0);
    }
    let max = if privileged {
        PARAM_COPY_MAX_PRIVILEGED
    } else {
        PARAM_COPY_MAX
    };
    if pointer_nonnull && size > max {
        return Err(crate::rmapi::status::INVALID_ARGUMENT.0);
    }
    Ok(())
}

/// `NV20_SUBDEVICE_DIAG`-style pass-through objects: `BinaryApi` (0x2081) and `BinaryApiPrivileged`
/// (0x2082) override `resControl` in the 615 RM (`binapiControl_IMPL`, `binapiprivControl_IMPL`,
/// kernel/rmapi/binary_api.c): any command but a NULL one goes to GSP-RM as it is, without a table
/// lookup; the privileged class needs an administrator first (INSUFFICIENT_PERMISSIONS). `None`: not
/// such an object under `abi`; `Some(true)`: privileged.
pub fn binary_api(abi: Abi, class: u32) -> Option<bool> {
    match (abi, class) {
        (Abi::Gmc, 0x2081) => Some(false),
        (Abi::Gmc, 0x2082) => Some(true),
        _ => None,
    }
}

/// Whether nvdriver's own control body for `cmd` may run on a `size`-byte block. The bodies are
/// 580.178.04 implementations: under the 615 interface one runs only when 580 has the command with
/// exactly this parameter size (a control whose block changed or that 580 lacks is answered
/// NOT_SUPPORTED instead of being read or written with the 580 layout). Equal size is the guard
/// here, not a proof of an equal layout.
pub fn native_body_applies(abi: Abi, cmd: u32, size: u32) -> bool {
    match abi {
        Abi::R580 => true,
        // a GSS-legacy command is GSP-RM's alone in the 615 RM; never a 580 body.
        // `0x2080_01a3` (`GET_GPU_FABRIC_PROBE_INFO`, flags 0x118, CPU-RM local) grew from 56 to
        // 320 bytes in 615/620/621, keeping `NvU8 state` at offset 0 where `0` is `UNSUPPORTED`
        // (`subdevice_ctrl_gpu_kernel.c:3291-3295`), so nvdriver's zero-and-OK body matches both.
        Abi::Gmc => {
            !gss_legacy(abi, cmd)
                && if cmd == crate::rmapi::gpu::CMD_GPU_GET_FABRIC_PROBE_STATE {
                    size == crate::rmapi::r620_translate::SIZE_620_GPU_FABRIC_PROBE_INFO as u32
                } else {
                    crate::rmapi::server::control_info_in(Abi::R580, cmd)
                        .is_some_and(|m| m.param_size == size)
                }
        }
    }
}

#[cfg(test)]
#[path = "abi_tests.rs"]
mod tests;
