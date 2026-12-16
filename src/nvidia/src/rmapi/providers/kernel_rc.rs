//! RC watchdog request bookkeeping of KernelRc (GPU+0x20f8): `krcWatchdogChangeState`
//! `_nv042163rm`, reached from 0x2080220c (`_nv058617rm`, operation 0xc), 0x20802210
//! (`_nv058619rm`, operation 0xe) and from the subdevice destructor (operation 0xd).
//!
//! KernelRc +0x220, +0x224, +0x228 count the subdevices that hold an enable, a disable and
//! a soft-disable request; the subdevice remembers its own three requests (Subdevice
//! +0x689..+0x68b); bit 1 of the watchdog flags (+0x148) says "disabled". The three
//! operation tables (.rodata +0x4d50722, +0x4d5071d, +0x4d50718, indexed by operation -
//! 0xa) are 1,0,0,0,0 / 0,1,0,0,0 / 0,0,0,0,1. Executed with the counts and flags varied
//! (`gpu-slice3b`); the enable and disable commands themselves have no body here, so the
//! branches that need a request of those kinds are covered only through varied counts.
use crate::rmapi::status;
use nv_rs_abi::NvStatus;

pub const OP_ENABLE: u32 = 0xa;
pub const OP_DISABLE: u32 = 0xb;
pub const OP_RELEASE: u32 = 0xc;
pub const OP_CLIENT_DESTRUCTION: u32 = 0xd;
pub const OP_SOFT_DISABLE: u32 = 0xe;
/// Watchdog flags bit 1: disabled.
pub const FLAG_DISABLED: u32 = 2;

/// Host-side `KernelWatchdog` controls (`0x2080_2205`, `0x2080_2209..=0x2080_220c`, `0x2080_2210`):
/// handled 100% by CPU-RM `ControlNode`, never forwarded to GSP-RM or `gsp_bringup`.
pub const fn is_host_watchdog_control(cmd: u32) -> bool {
    matches!(
        cmd,
        0x2080_2205 | 0x2080_2209 | 0x2080_220a | 0x2080_220b | 0x2080_220c | 0x2080_2210
    )
}

/// KernelRc +0x220, +0x224, +0x228 and +0x148.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Watchdog {
    pub enable_requests: i32,
    pub disable_requests: i32,
    pub soft_disable_requests: i32,
    pub flags: u32,
}

impl Watchdog {
    pub const fn new() -> Self {
        Self {
            enable_requests: 0,
            disable_requests: 0,
            soft_disable_requests: 0,
            flags: 0,
        }
    }
}

/// The requests one subdevice holds: enable, disable, soft disable.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Requests {
    pub enable: bool,
    pub disable: bool,
    pub soft_disable: bool,
}

fn step(count: &mut i32, previous: bool, current: bool) {
    if !previous && current {
        *count = count.wrapping_add(1);
    } else if previous && !current {
        *count = count.wrapping_sub(1);
    }
}

/// `_nv042163rm`.
pub fn change_state(watchdog: &mut Watchdog, holder: &mut Requests, operation: u32) -> NvStatus {
    let current = match operation {
        OP_ENABLE => Requests {
            enable: true,
            ..Requests::default()
        },
        OP_DISABLE => Requests {
            disable: true,
            ..Requests::default()
        },
        OP_RELEASE | OP_CLIENT_DESTRUCTION => Requests::default(),
        OP_SOFT_DISABLE => Requests {
            soft_disable: true,
            ..Requests::default()
        },
        _ => return status::INVALID_ARGUMENT,
    };
    if (watchdog.disable_requests != 0 && current.enable)
        || (watchdog.enable_requests != 0 && current.disable)
    {
        return status::STATE_IN_USE;
    }
    let before = *watchdog;
    step(&mut watchdog.enable_requests, holder.enable, current.enable);
    step(
        &mut watchdog.disable_requests,
        holder.disable,
        current.disable,
    );
    step(
        &mut watchdog.soft_disable_requests,
        holder.soft_disable,
        current.soft_disable,
    );
    *holder = current;
    if watchdog.enable_requests == 1
        && before.enable_requests == 0
        && watchdog.disable_requests == 0
    {
        // krcWatchdogEnable, inlined in the original as this flag update.
        watchdog.flags &= !FLAG_DISABLED;
    } else if (watchdog.disable_requests == 1
        && before.disable_requests == 0
        && watchdog.enable_requests == 0)
        || (watchdog.enable_requests == 0
            && watchdog.disable_requests == 0
            && (before.enable_requests > 0 || before.soft_disable_requests == 0)
            && watchdog.soft_disable_requests > 0)
    {
        watchdog.flags |= FLAG_DISABLED;
    }
    status::OK
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn requests_are_counted_once_per_holder() {
        let mut watchdog = Watchdog::new();
        let (mut first, mut second) = (Requests::default(), Requests::default());
        assert_eq!(
            change_state(&mut watchdog, &mut first, OP_SOFT_DISABLE),
            status::OK
        );
        assert_eq!(
            change_state(&mut watchdog, &mut first, OP_SOFT_DISABLE),
            status::OK
        );
        assert_eq!(
            change_state(&mut watchdog, &mut second, OP_SOFT_DISABLE),
            status::OK
        );
        assert_eq!((watchdog.soft_disable_requests, watchdog.flags), (2, 2));
        assert_eq!(
            change_state(&mut watchdog, &mut first, OP_CLIENT_DESTRUCTION),
            status::OK
        );
        assert_eq!(watchdog.soft_disable_requests, 1);
        // A disable request blocks an enable request and the other way round.
        assert_eq!(
            change_state(&mut watchdog, &mut first, OP_DISABLE),
            status::OK
        );
        assert_eq!(
            change_state(&mut watchdog, &mut second, OP_ENABLE),
            status::STATE_IN_USE
        );
        assert_eq!(
            change_state(&mut watchdog, &mut second, 0xf),
            status::INVALID_ARGUMENT
        );
    }
}
