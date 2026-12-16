//! Original 580 timeoutSet/timeoutCheck and local timeout policy.
//! Clock, thread-state and journal services must be supplied by their owners.
use core::num::NonZeroU32;
pub use nv_rs_abi::NvStatus;

pub mod config;

pub const DEFAULT: u32 = 1;
pub const USE_THREAD_STATE: u32 = 2;
pub const BYPASS_THREAD_STATE: u32 = 4;
pub const OS_TIMER: u32 = 8;
pub const OS_DELAY: u32 = 16;
pub const GPU_TIMER: u32 = 32;
pub const BYPASS_JOURNAL: u32 = 64;
pub const GPU_DELAY: u32 = 128;
pub const BYPASS_CPU_YIELD: u32 = 256;
pub const LOCAL_EXPIRED: u32 = 1 << 30;
pub const THREAD_EXPIRED: u32 = 1 << 31;
pub const EXPIRED: NvStatus = NvStatus(0x65);
pub const INVALID_STATE: NvStatus = NvStatus(0x40);

/// Runtime GPU identity, resolved by the owning GPU manager, not a PCI ID.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GpuId(pub u32);
pub struct Data {
    pub default_us: u32,
    pub default_flags: u32,
    pub gpu: Option<GpuId>,
}
#[derive(Clone, Copy)]
pub struct GpuState {
    pub attached_915: bool,
    pub reset_917: bool,
    pub reset_918: u16,
    pub reset_926: bool,
    pub emulation_90e: bool,
    pub timer_present: bool,
}
pub struct TimerCandidates {
    pub own: GpuId,
    pub parent: GpuId,
    pub parent_full_power: bool,
    pub parent_resuming: bool,
    pub parent_reset_917: bool,
}
impl TimerCandidates {
    pub fn selected(&self) -> GpuId {
        if self.own == self.parent
            || (!self.parent_full_power && !self.parent_resuming)
            || self.parent_reset_917
        {
            self.own
        } else {
            self.parent
        }
    }
}
/// Outer Err always means a service was unavailable/failed. A thread-state
/// service must return Ok(status) only after executing its actual policy.
pub trait Io {
    fn monotonic_ns(&mut self) -> Result<u64, NvStatus>;
    fn tick_resolution_ns(&mut self) -> Result<u64, NvStatus>;
    fn gpu_state(&mut self, gpu: GpuId) -> Result<GpuState, NvStatus>;
    fn timer_candidates(&mut self, gpu: GpuId) -> Result<TimerCandidates, NvStatus>;
    fn gpu_time_ns(&mut self, gpu: GpuId) -> Result<u64, NvStatus>;
    fn gpu_delay_ns(&mut self, gpu: GpuId, duration: u64) -> Result<(), NvStatus>;
    fn os_delay_us(&mut self, duration: u32) -> Result<(), NvStatus>;
    fn yield_cpu(&mut self, gpu: Option<GpuId>, bypass_journal: bool) -> Result<(), NvStatus>;
    fn thread_timeout(&mut self, gpu: Option<GpuId>) -> Result<NvStatus, NvStatus>;
    fn journal_timeout(&mut self, gpu: Option<GpuId>, source_line: u32) -> Result<(), NvStatus>;
    fn log_gpu_deadline(&mut self, current: u64, deadline: u64) -> Result<(), NvStatus>;
}
/// The result type of every [`Io`] service.
pub type IoResult<T> = core::result::Result<T, NvStatus>;

/// Implements [`Io`] by forwarding every service to one field of `$ty`.
/// Split providers use this so the forwarding list cannot drift between them.
#[macro_export]
macro_rules! forward_timeout_io {
    (impl<$($gen:ident $(: $bound:path)?),*> $ty:ty, $field:ident) => {
        impl<$($gen $(: $bound)?),*> $crate::gpu::timeout::Io for $ty {
            fn monotonic_ns(&mut self) -> $crate::gpu::timeout::IoResult<u64> {
                self.$field.monotonic_ns()
            }
            fn tick_resolution_ns(&mut self) -> $crate::gpu::timeout::IoResult<u64> {
                self.$field.tick_resolution_ns()
            }
            fn gpu_state(
                &mut self,
                gpu: $crate::gpu::timeout::GpuId,
            ) -> $crate::gpu::timeout::IoResult<$crate::gpu::timeout::GpuState> {
                self.$field.gpu_state(gpu)
            }
            fn timer_candidates(
                &mut self,
                gpu: $crate::gpu::timeout::GpuId,
            ) -> $crate::gpu::timeout::IoResult<$crate::gpu::timeout::TimerCandidates> {
                self.$field.timer_candidates(gpu)
            }
            fn gpu_time_ns(
                &mut self,
                gpu: $crate::gpu::timeout::GpuId,
            ) -> $crate::gpu::timeout::IoResult<u64> {
                self.$field.gpu_time_ns(gpu)
            }
            fn gpu_delay_ns(
                &mut self,
                gpu: $crate::gpu::timeout::GpuId,
                duration: u64,
            ) -> $crate::gpu::timeout::IoResult<()> {
                self.$field.gpu_delay_ns(gpu, duration)
            }
            fn os_delay_us(
                &mut self,
                duration: u32,
            ) -> $crate::gpu::timeout::IoResult<()> {
                self.$field.os_delay_us(duration)
            }
            fn yield_cpu(
                &mut self,
                gpu: Option<$crate::gpu::timeout::GpuId>,
                bypass_journal: bool,
            ) -> $crate::gpu::timeout::IoResult<()> {
                self.$field.yield_cpu(gpu, bypass_journal)
            }
            fn thread_timeout(
                &mut self,
                gpu: Option<$crate::gpu::timeout::GpuId>,
            ) -> $crate::gpu::timeout::IoResult<$crate::gpu::timeout::NvStatus> {
                self.$field.thread_timeout(gpu)
            }
            fn journal_timeout(
                &mut self,
                gpu: Option<$crate::gpu::timeout::GpuId>,
                source_line: u32,
            ) -> $crate::gpu::timeout::IoResult<()> {
                self.$field.journal_timeout(gpu, source_line)
            }
            fn log_gpu_deadline(
                &mut self,
                current: u64,
                deadline: u64,
            ) -> $crate::gpu::timeout::IoResult<()> {
                self.$field.log_gpu_deadline(current, deadline)
            }
        }
    };
}

pub struct Token {
    remaining_or_deadline: u64,
    flags: u32,
    timer_gpu: Option<GpuId>,
}
/// The two default-timeout operations required by GV100 BIF LoadIo. The safety
/// cap is independent of clock expiry and must never manufacture EXPIRED.
pub struct Session {
    data: Data,
    token: Option<Token>,
    poll_limit: NonZeroU32,
}
impl Session {
    pub const fn new(data: Data, poll_limit: NonZeroU32) -> Self {
        Self {
            data,
            token: None,
            poll_limit,
        }
    }
    pub const fn gpu_id(&self) -> Option<GpuId> {
        self.data.gpu
    }
    pub fn begin<I: Io>(&mut self, io: &mut I) -> Result<NonZeroU32, NvStatus> {
        self.begin_with(io, 0, 0)
    }
    pub fn begin_with<I: Io>(
        &mut self,
        io: &mut I,
        requested_us: u32,
        flags: u32,
    ) -> Result<NonZeroU32, NvStatus> {
        self.token = None;
        self.token = Some(Token::start(io, &self.data, requested_us, flags)?);
        Ok(self.poll_limit)
    }
    pub fn check<I: Io>(&mut self, io: &mut I, source_line: u32) -> Result<NvStatus, NvStatus> {
        self.token
            .as_mut()
            .ok_or(INVALID_STATE)?
            .check(io, &self.data, source_line)
    }
}
impl Token {
    /// No timeout interval or clock source is invented when defaults are used.
    pub fn start<I: Io + ?Sized>(
        io: &mut I,
        data: &Data,
        requested_us: u32,
        mut flags: u32,
    ) -> Result<Self, NvStatus> {
        if flags == 0 || flags & DEFAULT != 0 || flags & 0xb8 == 0 {
            flags |= data.default_flags;
        }
        let duration = if requested_us == 0 {
            if flags & BYPASS_THREAD_STATE == 0 && flags & (OS_TIMER | OS_DELAY) != 0 {
                flags |= USE_THREAD_STATE;
            }
            data.default_us
        } else {
            requested_us
        };
        let mut token = Self {
            remaining_or_deadline: u64::from(duration),
            flags,
            timer_gpu: None,
        };
        let ns = u64::from(duration) * 1000;
        if flags & OS_TIMER != 0 {
            // Original calls tick-resolution before the monotonic clock.
            let resolution = io.tick_resolution_ns()?;
            let now = io.monotonic_ns()?;
            token.remaining_or_deadline = ns.wrapping_add(resolution).wrapping_add(now);
        } else if flags & (GPU_TIMER | GPU_DELAY) != 0 {
            let gpu = data.gpu.ok_or(INVALID_STATE)?;
            let selected = io.timer_candidates(gpu)?.selected();
            token.timer_gpu = Some(selected);
            if !io.gpu_state(selected)?.timer_present {
                return Err(INVALID_STATE);
            }
            if flags & GPU_TIMER != 0 {
                token.remaining_or_deadline = io.gpu_time_ns(selected)?.wrapping_add(ns);
            }
        }
        Ok(token)
    }
    pub const fn flags(&self) -> u32 {
        self.flags
    }
    pub const fn remaining_or_deadline(&self) -> u64 {
        self.remaining_or_deadline
    }
    pub const fn timer_gpu(&self) -> Option<GpuId> {
        self.timer_gpu
    }
    fn local<I: Io + ?Sized>(&mut self, io: &mut I) -> Result<NvStatus, NvStatus> {
        let expired = if self.flags & OS_TIMER != 0 {
            io.monotonic_ns()? >= self.remaining_or_deadline
        } else if self.flags & OS_DELAY != 0 {
            io.os_delay_us(100)?;
            let decrement = match self.timer_gpu {
                Some(gpu) if io.gpu_state(gpu)?.emulation_90e => 100_000,
                _ => 100,
            };
            self.remaining_or_deadline = self.remaining_or_deadline.saturating_sub(decrement);
            self.remaining_or_deadline == 0
        } else if self.flags & (GPU_TIMER | GPU_DELAY) != 0 {
            let Some(gpu) = self.timer_gpu else {
                return Ok(INVALID_STATE);
            };
            let state = io.gpu_state(gpu)?;
            // The original local predicate checks only the low byte at918;
            // timeoutCheck's earlier reset test checks the whole word.
            if !state.attached_915 || state.reset_918 as u8 != 0 {
                return Ok(EXPIRED);
            }
            if !state.timer_present {
                return Ok(INVALID_STATE);
            }
            io.gpu_delay_ns(gpu, 5000)?;
            if self.flags & GPU_TIMER != 0 {
                let current = io.gpu_time_ns(gpu)?;
                if current >= self.remaining_or_deadline {
                    if self.flags & BYPASS_JOURNAL == 0 {
                        io.log_gpu_deadline(current, self.remaining_or_deadline)?;
                    }
                    true
                } else {
                    false
                }
            } else {
                self.remaining_or_deadline = self.remaining_or_deadline.saturating_sub(5);
                self.remaining_or_deadline == 0
            }
        } else {
            return Ok(INVALID_STATE);
        };
        Ok(if expired { EXPIRED } else { NvStatus::OK })
    }
    pub fn check<I: Io + ?Sized>(
        &mut self,
        io: &mut I,
        data: &Data,
        source_line: u32,
    ) -> Result<NvStatus, NvStatus> {
        if let Some(gpu) = data.gpu {
            let s = io.gpu_state(gpu)?;
            if s.reset_917 || s.reset_918 != 0 || s.reset_926 {
                // Exact early exit: neither status flag, yield nor journal.
                return Ok(EXPIRED);
            }
        }
        if self.flags & BYPASS_CPU_YIELD == 0 {
            io.yield_cpu(data.gpu, self.flags & BYPASS_JOURNAL != 0)?;
        }
        let mut status = NvStatus::OK;
        if self.flags & USE_THREAD_STATE == 0 {
            status = self.local(io)?;
            if status == EXPIRED {
                self.flags |= LOCAL_EXPIRED;
            }
        }
        if status != EXPIRED && self.flags & BYPASS_THREAD_STATE == 0 {
            status = io.thread_timeout(data.gpu)?;
            if status == EXPIRED {
                self.flags |= THREAD_EXPIRED;
            } else if status != NvStatus::OK && self.flags & USE_THREAD_STATE != 0 {
                status = self.local(io)?;
                if status == EXPIRED {
                    self.flags |= LOCAL_EXPIRED;
                }
            }
        }
        // Original _nv059468 threadPriorityThrottle is a proven return-only.
        if status == EXPIRED && self.flags & BYPASS_JOURNAL == 0 {
            io.journal_timeout(data.gpu, source_line)?;
        }
        Ok(status)
    }
}

#[cfg(test)]
#[path = "timeout_tests.rs"]
mod tests;
