//! Userspace RM API of the original driver (580.178.04): escape routing, the resource
//! server's handle database, the client-level controls, and the device, subdevice,
//! BinaryApi and confidential-compute classes with their information controls, and the
//! address-space classes (`vaspace`).
//!
//! Every rule here was taken from the original's instructions. The oracle is
//! `tools/check_rmapi_binary.py`, which executes `_nv000800rm` (RmIoctl) and everything
//! beneath it under instruction emulation; `rmapi::oracle_tests` replays its record
//! (`target/rmapi/original-rmapi.txt`) against this module. Design, evidence classes and
//! the list of what is and is not implemented are in
//! `analysis/closed-driver-580/rmapi-implementation-notes.md`.
//!
//! No userspace pointer is dereferenced here: the OS adapter copies the escape block and
//! the parameter block in and out.
pub mod abi;
pub mod alloc_registry;
pub mod build_versions;
pub mod cache;
pub mod channel;
pub mod channel_image;
pub mod client;
pub mod control_access;
mod control_lookup;
pub mod control_table;
mod ctrl_common;
pub mod ctrl_ext;
pub mod ctrl_ext10;
pub mod ctrl_ext2;
pub mod ctrl_ext3;
pub mod ctrl_ext4;
pub mod ctrl_ext5;
pub mod ctrl_ext6;
pub mod ctrl_ext7;
pub mod ctrl_ext8;
pub mod ctrl_ext9;
pub mod escape;
pub mod event;
pub mod gpu;
pub mod mem_mapper;
pub mod memory;
pub mod node;
pub mod nvml_ctrl;
pub mod pid_info;
pub mod providers;
pub mod r620_translate;
pub mod rusd;
pub mod server;
pub mod slab;
pub mod status;
pub mod system;
pub mod vaspace;

/// Runs an extended control through the REA batches in their established order.
///
/// The batch order is part of the original dispatch behavior: the first batch
/// that knows the command wins. Keep every caller on this path so a new batch
/// cannot be added to one call site and forgotten at another.
pub(crate) fn dispatch_extended(cmd: u32, params: &mut [u8]) -> Option<nv_rs_abi::NvStatus> {
    ctrl_ext::dispatch(cmd, params)
        .or_else(|| ctrl_ext2::dispatch(cmd, params))
        .or_else(|| ctrl_ext3::dispatch(cmd, params))
        .or_else(|| ctrl_ext4::dispatch(cmd, params))
        .or_else(|| ctrl_ext5::dispatch(cmd, params))
        .or_else(|| ctrl_ext6::dispatch(cmd, params))
        .or_else(|| ctrl_ext7::dispatch(cmd, params))
        .or_else(|| ctrl_ext8::dispatch(cmd, params))
        .or_else(|| ctrl_ext9::dispatch(cmd, params))
        .or_else(|| ctrl_ext10::dispatch(cmd, params))
}

#[cfg(test)]
mod channel_oracle_tests;
#[cfg(test)]
mod channel_tests;
#[cfg(test)]
mod fuzz_tests;
#[cfg(test)]
mod gp100_clock_stock_tests;
#[cfg(test)]
mod gpu_tests;
#[cfg(test)]
mod memory_tests;
#[cfg(test)]
mod oracle_tests;
#[cfg(test)]
mod replay_tests;
#[cfg(test)]
mod scrub_glue_tests;
#[cfg(test)]
mod server_tests;
