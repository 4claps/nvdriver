//! Selected physical GV100 RM invalidate and paired system-memory flush.
//! These status predicates do not establish channel/producer quiescence.
use crate::gpu::{
    registers::RegisterIo,
    timeout::{self, GpuId, Session},
};
use nv_rs_abi::NvStatus;
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Phase {
    Prepared,
    Space,
    Ack,
    FlushStart,
    Flush,
    Complete,
    Skipped,
    Failed,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    State,
    Address,
    ForeignSession,
    Service(NvStatus),
    Executed(NvStatus),
    SafetyCap,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Poll {
    Pending,
    Complete,
    Skipped,
}
/// Actual ordinary-thread state services used by original 018613. An outer
/// failure means the operation was unavailable; executed reset status is ignored.
pub trait FlushServices {
    fn reset_current_thread_timeout(&mut self) -> Result<NvStatus, NvStatus>;
    fn blocked_91e(&mut self, gpu: GpuId) -> Result<bool, NvStatus>;
}
// Compatibility adapter for independent split providers. The combined path
// itself receives one mutable context and never creates overlapping borrows.
struct Split<'a, R, T, S> {
    registers: &'a mut R,
    timing: &'a mut T,
    services: &'a mut S,
}
impl<R: RegisterIo, T, S> RegisterIo for Split<'_, R, T, S> {
    fn read32(&mut self, offset: u32) -> Result<u32, NvStatus> {
        self.registers.read32(offset)
    }
    fn write32(&mut self, offset: u32, value: u32) -> Result<(), NvStatus> {
        self.registers.write32(offset, value)
    }
}
crate::forward_timeout_io!(impl<R, T: timeout::Io, S> Split<'_, R, T, S>, timing);
impl<R, T, S: FlushServices> FlushServices for Split<'_, R, T, S> {
    fn reset_current_thread_timeout(&mut self) -> Result<NvStatus, NvStatus> {
        self.services.reset_current_thread_timeout()
    }
    fn blocked_91e(&mut self, gpu: GpuId) -> Result<bool, NvStatus> {
        self.services.blocked_91e(gpu)
    }
}
/// Stateful exact selected leaf operations. The enclosing owner must retain its
/// serialized register lease and every table/target/instance pin on ANY failure.
pub struct Invalidate {
    phase: Phase,
    gpu: GpuId,
    target: u32,
    target_high: u32,
    remaining: u32,
    last_flush_check: NvStatus,
    flushes: u8,
    failure: Option<Error>,
}
fn reset(s: &timeout::GpuState) -> bool {
    s.reset_917 || s.reset_918 != 0 || s.reset_926
}
impl Invalidate {
    /// Physical monolithic PF only, with selected HAL proven and RM wrapper
    /// admission (no SLI/FW bypass, real initialized/runtime state) already checked.
    /// This address is the owned coherent root descriptor's device address.
    pub fn coherent_root(gpu: GpuId, address: u64) -> Result<Self, Error> {
        if address & 4095 != 0 || address >> 60 != 0 {
            return Err(Error::Address);
        }
        Ok(Self {
            phase: Phase::Prepared,
            gpu,
            target: ((address >> 12) as u32) << 4,
            target_high: (address >> 40) as u32,
            remaining: 0,
            last_flush_check: NvStatus::OK,
            flushes: 2,
            failure: None,
        })
    }
    pub fn phase(&self) -> Phase {
        self.phase
    }
    pub fn failure(&self) -> Option<Error> {
        self.failure
    }
    pub fn flushes_remaining(&self) -> u8 {
        self.flushes
    }
    pub fn begin<T: timeout::Io>(
        &mut self,
        timing: &mut T,
        session: &mut Session,
    ) -> Result<(), Error> {
        if self.phase != Phase::Prepared {
            return Err(Error::State);
        }
        let result = (|| {
            if session.gpu_id() != Some(self.gpu) {
                return Err(Error::ForeignSession);
            }
            let s = timing.gpu_state(self.gpu).map_err(Error::Service)?;
            if reset(&s) {
                self.phase = Phase::Skipped;
                return Ok(());
            }
            // Original040843 passes requested_us=0, flags=0x105. This
            // inherits actual defaults while bypassing thread checks/yield for
            // the shared Space/Ack local deadline. FB flush starts below keep0.
            self.remaining = session
                .begin_with(
                    timing,
                    0,
                    timeout::DEFAULT | timeout::BYPASS_THREAD_STATE | timeout::BYPASS_CPU_YIELD,
                )
                .map_err(Error::Service)?
                .get();
            self.phase = Phase::Space;
            Ok(())
        })();
        if let Err(e) = result {
            self.fail(e);
        }
        result
    }
    /// Abandon CPU serialization for explicit recovery; no hardware quiescence
    /// or memory-release permission is produced.
    pub fn abandon(&mut self) {
        if self.phase != Phase::Complete {
            self.fail(Error::State);
        }
    }
    fn fail(&mut self, error: Error) {
        self.failure = Some(error);
        self.phase = Phase::Failed;
    }
    fn check_budget(&mut self) -> Result<(), Error> {
        if self.remaining == 0 {
            return Err(Error::SafetyCap);
        }
        self.remaining -= 1;
        Ok(())
    }
    /// One bounded transition. Space/ack propagate EVERY executed timeout error;
    /// FB flush checks completion before its PRIOR EXPIRED status, and ignores
    /// executed non-EXPIRED timeout statuses exactly as the original does.
    pub fn poll<R: RegisterIo, T: timeout::Io, S: FlushServices>(
        &mut self,
        registers: &mut R,
        timing: &mut T,
        session: &mut Session,
        services: &mut S,
    ) -> Result<Poll, Error> {
        self.poll_on(
            &mut Split {
                registers,
                timing,
                services,
            },
            session,
        )
    }
    /// One owner supplies registers, timing and current-thread flush services.
    /// Reborrows are sequential, so GPU_TIMER and thread services can share
    /// their real operation guard/Entry without mutable aliases or reacquisition.
    pub fn poll_on<C: RegisterIo + timeout::Io + FlushServices>(
        &mut self,
        context: &mut C,
        session: &mut Session,
    ) -> Result<Poll, Error> {
        if !matches!(
            self.phase,
            Phase::Space
                | Phase::Ack
                | Phase::FlushStart
                | Phase::Flush
                | Phase::Complete
                | Phase::Skipped
        ) {
            return Err(Error::State);
        }
        let result = self.step(context, session);
        if let Err(e) = result {
            self.fail(e);
        }
        result
    }
    fn step<C: RegisterIo + timeout::Io + FlushServices>(
        &mut self,
        context: &mut C,
        session: &mut Session,
    ) -> Result<Poll, Error> {
        if session.gpu_id() != Some(self.gpu) {
            return Err(Error::ForeignSession);
        }
        match self.phase {
            Phase::Complete => return Ok(Poll::Complete),
            Phase::Skipped => return Ok(Poll::Skipped),
            Phase::FlushStart => {
                // Original 059492's actual executed status is discarded.
                let _executed = context
                    .reset_current_thread_timeout()
                    .map_err(Error::Service)?;
                self.remaining = session.begin(context).map_err(Error::Service)?.get();
                self.phase = Phase::Flush;
                self.last_flush_check = NvStatus::OK;
                context.write32(0x70000, 1).map_err(Error::Service)?;
                let s = context.gpu_state(self.gpu).map_err(Error::Service)?;
                if reset(&s)
                    || !s.attached_915
                    || context.blocked_91e(self.gpu).map_err(Error::Service)?
                {
                    self.phase = Phase::Skipped;
                    return Ok(Poll::Skipped);
                }
                return Ok(Poll::Pending);
            }
            _ => {}
        }
        let flush = self.phase == Phase::Flush;
        let status = context
            .read32(if flush { 0x70000 } else { 0x100c80 })
            .map_err(Error::Service)?;
        let done = match self.phase {
            Phase::Space => status & 0xff0000 != 0,
            Phase::Ack => status & 0x8000 != 0,
            Phase::Flush => status & 3 == 0,
            _ => return Err(Error::State),
        };
        if done {
            match self.phase {
                Phase::Space => {
                    // 040941: coherent system aperture encodes target bit 1 as 0.
                    context
                        .write32(0x100cb8, self.target)
                        .map_err(Error::Service)?;
                    context
                        .write32(0x100cec, self.target_high)
                        .map_err(Error::Service)?;
                    self.phase = Phase::Ack; // uncertainty retained BEFORE trigger.
                    context
                        .write32(0x100cbc, 0x800000c1)
                        .map_err(Error::Service)?;
                }
                Phase::Ack => self.phase = Phase::FlushStart,
                Phase::Flush => {
                    self.flushes -= 1;
                    if self.flushes == 0 {
                        self.phase = Phase::Complete;
                        return Ok(Poll::Complete);
                    }
                    self.phase = Phase::FlushStart;
                }
                _ => return Err(Error::State),
            }
            return Ok(Poll::Pending);
        }
        if flush && self.last_flush_check == timeout::EXPIRED {
            return Err(Error::Executed(timeout::EXPIRED));
        }
        let s = context.gpu_state(self.gpu).map_err(Error::Service)?;
        if reset(&s) {
            if flush {
                self.phase = Phase::Skipped;
                return Ok(Poll::Skipped);
            }
            return Err(Error::Executed(NvStatus(0x10)));
        }
        if !s.attached_915 {
            if flush {
                self.phase = Phase::Skipped;
                return Ok(Poll::Skipped);
            }
            return Err(Error::Executed(NvStatus(0xf)));
        }
        self.check_budget()?;
        let check = session
            .check(
                context,
                match self.phase {
                    Phase::Space => 0xb2,
                    Phase::Ack => 0xdd,
                    _ => 0x2a3,
                },
            )
            .map_err(Error::Service)?;
        if flush {
            self.last_flush_check = check;
        } else if check != NvStatus::OK {
            return Err(Error::Executed(check));
        }
        Ok(Poll::Pending)
    }
}

#[cfg(test)]
#[path = "rm_tlb_tests.rs"]
mod tests;
