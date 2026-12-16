//! Zero-touch per-GPU silicon calibrator, persistent profile store, and live fault ratchet
//! for `nvidia_rs` (100% pure Rust, zero external crates).

pub mod bench;
pub mod calibrate;
pub mod gpu;
pub mod kmsg;
pub mod profile;
pub mod sys;
pub mod sysfs;
