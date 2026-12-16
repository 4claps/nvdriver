//! Who may run an RM control: the flag checks of the original's control prologue.
//!
//! Every control issued from outside RM passes the server prologue `_nv056311rm` (0x06c6e640),
//! whose first step `_nv056312rm` (0x06207cf0) applies the exported method's flags before the
//! handler runs. On bare metal (no vGPU host branch), after the access-right check and the
//! ROUTE_TO_PHYSICAL refusal of a virtual GPU:
//!
//! * 0x06207d55: a command flagged INTERNAL (0x80) from a caller that is not RM itself is
//!   NOT_SUPPORTED (0x56);
//! * 0x06207e70: `rmControlValidateClientPrivilegeAccess` `_nv054096rm` (0x06207c80), with the
//!   caller's `API_SECURITY_INFO.privLevel` (0 user, 1 user with administrator rights, 2 and
//!   above kernel), decides the rest:
//!   * 0x06207c88: PRIVILEGED (0x4) and privilege level 0: INSUFFICIENT_PERMISSIONS (0x1b);
//!   * 0x06207c96: any of PRIVILEGED, NON_PRIVILEGED (0x8) or INTERNAL: allowed;
//!   * 0x06207ca8: otherwise (a kernel-only command) only privilege level 2 and above.
//!
//! The same `_nv054096rm` guards the control-cache lookups `_nv054212rm` / `_nv054210rm` (its only
//! other callers), so a cached reply and a handler answer obey one rule.
//!
//! The access-right check of the prologue (`rsAccessCheckRights`, RS_ACCESS_NICE on five
//! NON_PRIVILEGED commands) is not part of this module.
use crate::rmapi::cache::{FLAG_INTERNAL, FLAG_NON_PRIVILEGED, FLAG_PRIVILEGED};
use crate::rmapi::control_table::ControlMethod;
use crate::rmapi::status;
use nv_rs_abi::NvStatus;

/// The caller's `RS_PRIV_LEVEL` as `_nv054096rm` reads it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PrivLevel {
    /// `RS_PRIV_LEVEL_USER` (0).
    User,
    /// `RS_PRIV_LEVEL_USER_ROOT` (1): a user caller with administrator rights.
    UserRoot,
    /// `RS_PRIV_LEVEL_KERNEL` and above (2 and up).
    Kernel,
}

impl PrivLevel {
    /// The level of a caller from user space: `UserRoot` with administrator rights.
    pub const fn of_user(admin: bool) -> Self {
        if admin {
            Self::UserRoot
        } else {
            Self::User
        }
    }
}

impl ControlMethod {
    /// `rmControlValidateClientPrivilegeAccess` `_nv054096rm`: whether a caller at `level` may
    /// run this control (see the module documentation for the addresses).
    pub const fn privilege_allows(&self, level: PrivLevel) -> bool {
        if self.flags & FLAG_PRIVILEGED != 0 && matches!(level, PrivLevel::User) {
            return false;
        }
        self.flags & (FLAG_PRIVILEGED | FLAG_NON_PRIVILEGED | FLAG_INTERNAL) != 0
            || matches!(level, PrivLevel::Kernel)
    }

    /// The flag checks of the control prologue `_nv056312rm` for a request at `level`, in the
    /// original's order: INTERNAL, then [`Self::privilege_allows`].
    ///
    /// nvdriver's in-kernel RM clients (`nvidia_rs_modeset`, the integrated UVM) stand where the
    /// original's own RM-internal calls stand: they pass, as in the GSP-RM route
    /// (`gsp_route::validate`).
    pub const fn caller_check(&self, level: PrivLevel) -> Result<(), NvStatus> {
        if matches!(level, PrivLevel::Kernel) {
            return Ok(());
        }
        if self.flags & FLAG_INTERNAL != 0 {
            return Err(status::NOT_SUPPORTED);
        }
        if !self.privilege_allows(level) {
            return Err(status::INSUFFICIENT_PERMISSIONS);
        }
        Ok(())
    }
}

#[cfg(test)]
#[path = "control_access_tests.rs"]
mod tests;
