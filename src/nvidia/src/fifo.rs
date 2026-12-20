//! GV100 PF RAMFC and FIFO publication. All addresses belong to retained DMA/VM
//! owners. This module neither initializes GR nor grants a GPU-ready capability.
pub mod context;
pub mod deadline;
pub mod ids;
pub mod init;
pub mod load;
pub mod lpwr;
pub mod preempt;
pub mod reset;
pub mod switch;
pub mod timeslice;
use crate::mmu::ramin::Aperture;
use nv_rs_abi::NvStatus;
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    Argument,
    Unavailable(NvStatus),
    Executed(NvStatus),
    State,
}
#[derive(Clone, Copy)]
pub struct RamfcParameters {
    pub gpfifo_va: u64,
    pub gpfifo_entries: u32,
    pub channel_id: u16,
    pub veid: u8,
    pub device_mask: u32,
    pub default_device: u8,
    pub acquire_timeout_ms: u32,
    pub acquire_timeout_enabled: bool,
    pub privileged: bool,
    pub flag_3f9: bool,
    pub engine_mode_84c: Option<u32>,
    /// Already encoded GPU fault-method-buffer pointer from the actual group's
    /// descriptor table. A CPU pointer or arbitrary physical/DMA address is not
    /// an interchangeable value. None preserves existing220/224 words.
    pub method_buffer: Option<u64>,
}
/// Narrow required software-timeslice registration, engine metadata lookup and
/// actual system-memory publication flush used by028300. No whole constructor
/// delegate; every RAMFC byte mutation below is concrete.
pub trait RamfcServices {
    fn register_timeslice(&mut self) -> Result<NvStatus, NvStatus>;
    fn resolve_copy_engine_runlist(&mut self) -> Result<NvStatus, NvStatus>;
    /// Publish these exact already-constructed bytes to the owned instance and
    /// perform the real SYS-memory flush. The adapter must preserve VM-owned
    /// fields and retain partial writes on error; flushing a scratch copy is
    /// insufficient.
    fn flush_system_memory(&mut self, ramfc: &[u8]) -> Result<NvStatus, NvStatus>;
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RamfcCompletion {
    pub timeslice_status: NvStatus,
    pub flush_status: NvStatus,
}
fn put(memory: &mut [u8], offset: usize, value: u32) {
    memory[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
}
fn get(memory: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes(memory[offset..offset + 4].try_into().unwrap())
}
fn service(result: Result<NvStatus, NvStatus>) -> Result<NvStatus, Error> {
    result.map_err(Error::Unavailable)
}
/// Exact028157 mantissa/exponent reduction used by selected027984 acquire
/// timeout policy. Inputs are an unsigned64 duration and16/4-bit field widths.
pub(crate) fn acquire_word(p: RamfcParameters) -> u32 {
    if p.acquire_timeout_ms == 0 && !p.acquire_timeout_enabled {
        return 0x7ffff902;
    }
    let ticks = if p.acquire_timeout_ms == 0 {
        0x1dcd65
    } else {
        (u64::from(p.acquire_timeout_ms) * 1_000_000) >> 10
    };
    let exponent = if ticks < 65536 {
        0
    } else {
        (64 - ticks.leading_zeros() - 16).min(15)
    };
    let mantissa = (ticks >> exponent).min(65535) as u32;
    0x80000102 | (exponent << 11) | (mantissa << 15)
}
pub(crate) fn gpfifo_base_words(va: u64, entries: u32) -> [u32; 2] {
    [
        va as u32,
        ((va >> 32) as u32 & 0xff) | (entries.trailing_zeros() << 16),
    ]
}

/// Original028300's selected ordinary creation path. Preserves MMU-owned PDB,
/// VA-limit/ATS/subcontext words. Failure preserves all already-written bytes;
/// the caller retains the unpublished instance for recovery, never schedules it.
pub fn initialize_ramfc(
    memory: &mut [u8],
    p: RamfcParameters,
    services: &mut impl RamfcServices,
) -> Result<RamfcCompletion, Error> {
    if memory.len() < 0x228
        || p.channel_id >= 4096
        || p.veid >= 64
        || p.default_device >= 32
        || !p.gpfifo_entries.is_power_of_two()
    {
        return Err(Error::Argument);
    }
    memory[..0x200].fill(0);
    let [base_lo, base_hi] = gpfifo_base_words(p.gpfifo_va, p.gpfifo_entries);
    put(memory, 0x48, base_lo);
    put(memory, 0x4c, base_hi);
    put(memory, 0x10, 0xface);
    put(memory, 0x84, 0x20400000);
    let mask = if p.device_mask == 0 {
        1u32 << p.default_device
    } else {
        p.device_mask
    };
    put(memory, 0x94, 0x30000000 | (mask & 0xfff));
    // hwtest 16 (stock GM107 mmiotrace): the stock driver writes RAMFC +0x9c =
    // 0x100 on every channel; the old code left it 0.
    put(memory, 0x9c, 0x100);
    put(memory, 0x30, acquire_word(p));
    let timeslice_status = service(services.register_timeslice())?;
    //028021 logs/ignores an executed registration error, then still writes f8.
    put(memory, 0xf8, 0x10003080);
    put(memory, 0xe8, u32::from(p.channel_id));
    put(memory, 0xe4, if p.privileged { 0x20 } else { 0 });
    put(memory, 0xfc, u32::from(p.veid) << 8);
    put(
        memory,
        0x218,
        (get(memory, 0x218) & !0x3f) | u32::from(p.veid),
    );
    put(memory, 0xf4, if p.flag_3f9 { 0x100 } else { 0 });
    if let Some(pointer) = p.method_buffer {
        put(memory, 0x220, pointer as u32);
        put(memory, 0x224, (pointer >> 32) as u32);
    }
    put(
        memory,
        0xf4,
        get(memory, 0xf4)
            | 0x1000
            | if p.engine_mode_84c == Some(2) {
                0x20
            } else {
                0
            },
    );
    let status = service(services.resolve_copy_engine_runlist())?;
    if status != NvStatus::OK {
        return Err(Error::Executed(status));
    }
    //Original028292 creation=true skips preempt/FBflush before setting CE valid.
    put(memory, 0xac, get(memory, 0xac) | 0x20000);
    let flush_status = service(services.flush_system_memory(memory))?;
    Ok(RamfcCompletion {
        timeslice_status,
        flush_status,
    })
}
fn target(aperture: Aperture) -> u32 {
    match aperture {
        Aperture::Video => 0,
        Aperture::SystemCoherent => 2,
        Aperture::SystemNoncoherent => 3,
    }
}
/// Selected027684 CCSR bind word. SYS aperture bits are essential; Nouveau's
/// VRAM-only gk104 init does not supply these for a SYS-memory channel.
pub fn ccsr_binding(instance: u64, aperture: Aperture) -> Result<u32, Error> {
    if instance & 4095 != 0 || instance >= 1u64 << 40 {
        return Err(Error::Argument);
    }
    Ok(0x80000000 | (target(aperture) << 28) | ((instance >> 12) as u32))
}
/// Exact selected028203 command words. Caller holds its FIFO submission mutex
/// and verifies runlist ownership/removal before issuing either write.
pub fn runlist_command(
    address: u64,
    aperture: Aperture,
    runlist: u8,
    entries: u16,
) -> Result<[u32; 2], Error> {
    if address & 4095 != 0 || address >= 1u64 << 40 || runlist >= 16 {
        return Err(Error::Argument);
    }
    Ok([
        ((address >> 12) as u32) | (target(aperture) << 28),
        (u32::from(runlist) << 20) | u32::from(entries),
    ])
}
/// Original027749 (FIFO+3a0), applied after RAMFC construction. The USERD
/// pointer also belongs in RAMFC8/c; runlist fields do not replace this step.
pub fn userd_words(address: u64, aperture: Aperture) -> Result<[u32; 2], Error> {
    if address & 511 != 0 || address >= 1u64 << 40 {
        return Err(Error::Argument);
    }
    Ok([
        (address as u32) | target(aperture),
        ((address >> 32) as u32) & 0xff,
    ])
}
#[derive(Clone, Copy)]
pub struct RunlistChannel {
    pub tsg: u16,
    pub channel: u16,
    pub runqueue: u8,
    pub instance_address: u64,
    pub instance_aperture: Aperture,
    pub userd_address: u64,
    pub userd_aperture: Aperture,
    pub timeslice_scale: u8,
    pub timeslice_timeout: u8,
}
/// NVIDIA GV100 dev_ram.ref RAMRL field layout: a TSG header is mandatory,
/// even for a single channel. All SYS aperture bits are retained explicitly.
pub fn single_channel_runlist(p: RunlistChannel) -> Result<[u32; 8], Error> {
    ccsr_binding(p.instance_address, p.instance_aperture)?;
    userd_words(p.userd_address, p.userd_aperture)?;
    if p.channel >= 4096 || p.tsg >= 4096 || p.runqueue > 1 || p.timeslice_scale >= 16 {
        return Err(Error::Argument);
    }
    Ok([
        1 | (u32::from(p.timeslice_scale) << 16) | (u32::from(p.timeslice_timeout) << 24),
        1,
        u32::from(p.tsg),
        0,
        (p.userd_address as u32)
            | (target(p.instance_aperture) << 4)
            | (target(p.userd_aperture) << 6)
            | (u32::from(p.runqueue) << 1),
        (p.userd_address >> 32) as u32,
        (p.instance_address as u32) | u32::from(p.channel),
        (p.instance_address >> 32) as u32,
    ])
}
/// Exact selected040207/040204 CCSR command projection. These are enable-set
/// and enable-clear triggers, not ordinary writable enable-state bits.
pub fn ccsr_enable_command(raw: u32, enable: bool) -> u32 {
    raw | if enable { 0x400 } else { 0x800 }
}
/// Selected GV100040265 leaf. This encoding must not be generalized to Turing.
pub fn gv100_submit_token(channel: u32) -> Result<u32, Error> {
    if channel < 4096 {
        Ok(channel)
    } else {
        Err(Error::Argument)
    }
}
pub const USERD_BYTES: usize = 512;
pub const USERD_GP_GET: u64 = 0x88;
pub const USERD_GP_PUT: u64 = 0x8c;

#[cfg(test)]
mod tests {
    extern crate std;
    use super::*;
    use std::vec::Vec;
    struct Case {
        spec: [u32; 3],
        status: u32,
        digest: u64,
        events: &'static [u8],
    }
    include!("fifo_vectors.rs");
    struct PacketCase {
        spec: [u64; 9],
        words: [u32; 8],
    }
    include!("fifo_packet_vectors.rs");
    #[test]
    fn independent_nvidia_hardware_header_tsg_channel_packet_fields_match() {
        let aperture = |value| match value {
            0 => Aperture::Video,
            2 => Aperture::SystemCoherent,
            3 => Aperture::SystemNoncoherent,
            _ => panic!("target"),
        };
        for c in PACKETS {
            let [tsg, channel, runqueue, instance, userd, it, ut, scale, timeout] = c.spec;
            let actual = single_channel_runlist(RunlistChannel {
                tsg: tsg as u16,
                channel: channel as u16,
                runqueue: runqueue as u8,
                instance_address: instance,
                instance_aperture: aperture(it),
                userd_address: userd,
                userd_aperture: aperture(ut),
                timeslice_scale: scale as u8,
                timeslice_timeout: timeout as u8,
            });
            assert_eq!(actual, Ok(c.words));
        }
    }

    struct Services {
        failure: u32,
        events: Vec<u8>,
    }
    impl RamfcServices for Services {
        fn register_timeslice(&mut self) -> Result<NvStatus, NvStatus> {
            self.events.push(0);
            Ok(NvStatus(if self.failure == 1 { 0x65 } else { 0 }))
        }
        fn resolve_copy_engine_runlist(&mut self) -> Result<NvStatus, NvStatus> {
            self.events.push(1);
            Ok(NvStatus(if self.failure == 2 { 0x31 } else { 0 }))
        }
        fn flush_system_memory(&mut self, _: &[u8]) -> Result<NvStatus, NvStatus> {
            self.events.push(2);
            Ok(NvStatus(if self.failure == 3 { 0x51 } else { 0 }))
        }
    }
    fn digest(bytes: &[u8]) -> u64 {
        bytes.iter().fold(0xcbf29ce484222325, |v, b| {
            (v ^ u64::from(*b)).wrapping_mul(0x100000001b3)
        })
    }
    #[test]
    fn original_whole_ramfc_bytes_partial_failure_and_required_service_order_match() {
        for c in CASES {
            let [variant, timeout, failure] = c.spec;
            let mut memory = [0xa5; 4096];
            let p = RamfcParameters {
                gpfifo_va: 0x1234500000 + u64::from(variant) * 0x10000,
                gpfifo_entries: 1 << (1 + variant % 20),
                channel_id: ((variant * 127) & 0xfff) as u16,
                veid: (variant * 2) as u8,
                device_mask: if variant % 2 == 1 { 0 } else { variant },
                default_device: (variant % 12) as u8,
                acquire_timeout_ms: timeout,
                acquire_timeout_enabled: variant & 1 != 0,
                privileged: variant & 2 != 0,
                flag_3f9: variant & 4 != 0,
                engine_mode_84c: if variant & 8 != 0 {
                    Some(if variant & 16 != 0 { 2 } else { 1 })
                } else {
                    None
                },
                method_buffer: if variant % 3 != 0 {
                    Some(0x123456780000 + u64::from(variant) * 0x1000)
                } else {
                    None
                },
            };
            let mut services = Services {
                failure,
                events: Vec::new(),
            };
            let result = initialize_ramfc(&mut memory, p, &mut services);
            let status = match result {
                Ok(c) => c.flush_status.0,
                Err(Error::Executed(s)) => s.0,
                Err(e) => panic!("unexpected{e:?}"),
            };
            assert_eq!(status, c.status, "{variant} {timeout} {failure}");
            assert_eq!(digest(&memory), c.digest, "{variant} {timeout} {failure}");
            assert_eq!(services.events, c.events);
            assert_eq!(&memory[0x200..0x218], &[0xa5; 24]);
            assert_eq!(&memory[0x228..], &[0xa5; 4096 - 0x228]);
        }
    }
    #[test]
    fn original_sys_aperture_ccsr_and_runlist_command_words_match() {
        let aperture = |value| match value {
            0 => Aperture::Video,
            2 => Aperture::SystemCoherent,
            3 => Aperture::SystemNoncoherent,
            _ => panic!("target"),
        };
        assert_eq!(ORIGINAL_CHANNEL_CAPACITY as usize, ids::CHANNELS);
        for &(channel, raw, enabled, register, value) in OPERATIONS {
            assert_eq!(ccsr_enable_command(raw, enabled), value);
            assert_eq!(register, 0x800004 + channel * 8);
        }
        for &(channel, token) in TOKENS {
            assert_eq!(gv100_submit_token(channel), Ok(token));
        }
        for &(address, target, low, high) in USERDS {
            assert_eq!(userd_words(address, aperture(target)), Ok([low, high]));
        }
        for &(address, target, chid, register, value) in BINDINGS {
            assert_eq!(ccsr_binding(address, aperture(target)), Ok(value));
            assert_eq!(register, 0x800000 + chid * 8);
        }
        for &(address, target, runlist, count, low, high) in COMMANDS {
            assert_eq!(
                runlist_command(address, aperture(target), runlist as u8, count as u16),
                Ok([low, high])
            );
        }
        assert_eq!(
            ccsr_binding(1, Aperture::SystemCoherent),
            Err(Error::Argument)
        );
        assert_eq!(
            ccsr_binding(1 << 40, Aperture::SystemCoherent),
            Err(Error::Argument)
        );
        assert_eq!(
            runlist_command(0, Aperture::SystemCoherent, 16, 2),
            Err(Error::Argument)
        );
    }
}
