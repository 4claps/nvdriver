extern crate std;

use super::PrivLevel;
use crate::rmapi::control_table::{ControlMethod, METHODS};
use crate::rmapi::status;

include!("control_access_vectors.rs");

fn method(flags: u32) -> ControlMethod {
    ControlMethod {
        class: 0,
        id: 0x2080_e61e,
        flags,
        access_right: 0,
        param_size: 12,
        handler: 0,
    }
}

/// `RS_PRIV_LEVEL` as `_nv054096rm` compares it: 0 user, 1 user root, above 1 kernel.
fn level(raw: u32) -> PrivLevel {
    match raw {
        0 => PrivLevel::User,
        1 => PrivLevel::UserRoot,
        _ => PrivLevel::Kernel,
    }
}

#[test]
fn privilege_allows_matches_the_original_instructions() {
    assert!(CASES.len() >= 800);
    for &(flags, raw, stock) in CASES {
        let ours = if method(flags).privilege_allows(level(raw)) {
            status::OK.0
        } else {
            status::INSUFFICIENT_PERMISSIONS.0
        };
        assert_eq!(ours, stock, "flags {flags:#x} level {raw}");
    }
}

#[test]
fn every_exported_flags_word_is_in_the_vectors() {
    for m in METHODS.iter() {
        assert!(
            CASES.iter().any(|&(flags, _, _)| flags == m.flags),
            "{:#x} flags {:#x}",
            m.id,
            m.flags
        );
    }
}

#[test]
fn caller_check_refuses_internal_then_applies_privilege() {
    // INTERNAL comes first: a user root caller of an INTERNAL command is NOT_SUPPORTED.
    for flags in [0x80, 0x84, 0x88, 0x10248 | 0x80] {
        assert_eq!(
            method(flags).caller_check(PrivLevel::User),
            Err(status::NOT_SUPPORTED)
        );
        assert_eq!(
            method(flags).caller_check(PrivLevel::UserRoot),
            Err(status::NOT_SUPPORTED)
        );
        assert_eq!(method(flags).caller_check(PrivLevel::Kernel), Ok(()));
    }
    // 0x2080e61e (PMGR limit set, 0x44): administrators only.
    assert_eq!(
        method(0x44).caller_check(PrivLevel::User),
        Err(status::INSUFFICIENT_PERMISSIONS)
    );
    assert_eq!(method(0x44).caller_check(PrivLevel::UserRoot), Ok(()));
    // NON_PRIVILEGED: everyone.
    assert_eq!(method(0x48).caller_check(PrivLevel::User), Ok(()));
    // Kernel-only (no privilege flag): not even an administrator from user space.
    for flags in [0x0, 0x40, 0x101] {
        assert_eq!(
            method(flags).caller_check(PrivLevel::UserRoot),
            Err(status::INSUFFICIENT_PERMISSIONS)
        );
        assert_eq!(method(flags).caller_check(PrivLevel::Kernel), Ok(()));
    }
}

#[test]
fn user_levels() {
    assert_eq!(PrivLevel::of_user(false), PrivLevel::User);
    assert_eq!(PrivLevel::of_user(true), PrivLevel::UserRoot);
}
