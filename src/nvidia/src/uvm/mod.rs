//! UVM support of the original driver (580.178.04) for a Tesla V100.
//!
//! Two layers, studied in `analysis/closed-driver-580/uvm.md`:
//!
//! * `gpu_ops`: the RM side of the interface `nvidia-uvm` consumes (`rm_gpu_ops_*`, the
//!   closed object's half of `nvUvmInterface*`). It is part of the original `nvidia.ko`
//!   whichever UVM implementation sits on top. `gpu_ops` holds the session and GPU
//!   information; the per-context entry points are in `device`, `address_space`,
//!   `external_ptes` and `channel`, over the provider traits of `gpu_ops`, `objects` and
//!   `external_ptes`.
//! * `ioctl` and `va_space`: the CPU side of the `/dev/nvidia-uvm` ioctl interface as the
//!   open-source module of the same version implements it: structure layouts, per-file
//!   state, VA range tracking and the status of every malformed request. Everything that
//!   touches a GPU goes through the `va_space::Backend` provider.
//!
//! No user pointer is dereferenced here; the OS adapter copies parameter blocks in and out.
pub mod access_counter_packet;
pub mod address_space;
pub mod channel;
pub mod channel_stop;
pub mod device;
pub mod external_ptes;
pub mod fault_packet;
pub mod gpu_ops;
pub mod hmm;
pub mod interface_abi;
pub mod interface_dispatch;
pub mod ioctl;
pub mod lock_order;
pub mod managed;
pub mod mmu_v1;
pub mod mmu_v2;
pub mod mmu_v3;
pub mod objects;
pub mod pde0_split;
pub mod perf_heuristics;
pub mod pushbuffer;
pub mod r620_faults;
pub mod r620_irq;
pub mod r620_nonreplay;
pub mod r620_poll;
pub mod r620_service;
pub mod range_cursor;
pub mod replayable_faults;
pub mod status;
pub mod va_space;

#[cfg(test)]
mod gpu_ops2_tests;
#[cfg(test)]
mod gpu_ops_tests;
#[cfg(test)]
mod lock_order_tests;
#[cfg(test)]
mod managed_tests;
#[cfg(test)]
mod pde0_split_tests;
#[cfg(test)]
mod r620_faults_tests;
#[cfg(test)]
mod r620_irq_tests;
#[cfg(test)]
mod r620_nonreplay_tests;
#[cfg(test)]
mod r620_poll_tests;
#[cfg(test)]
mod r620_service_tests;
#[cfg(test)]
mod va_space_tests;
