//! Tegra194 `GV11B` (chip 0x15b) privring, sysmem FB and MMU PDB invalidate
//! sequences, plus the 32-byte MMU fault buffer entry decode.
//!
//! Reference: Tegra194 `GV11B` is absent from the discrete 580.178.04 binary; the
//! authoritative register and sequence source is NVIDIA L4T R36.5 `nvgpu`
//! (`hw_fb_gv11b.h`, `hw_gmmu_gv11b.h`, `fb_gm20b_fusa.c`, `fb_gv11b_fusa.c`,
//! `gm20b_priv_ring_enable`, as summarised in
//! `nouveau-gv11b/analysis/03-mmu-fb-fifo-ce-core.md`), while `0x100c80` PRI
//! FIFO space (`0x00ff_0000`) and empty (`0x8000`) polling matches the
//! 580.178.04-verified `gp106_sec2_tlb.rs` and `legacy_hal.rs` semantics. Not
//! yet run on live GV11B silicon (`[A]` offline-verified only).
//!
//! The polls are bounded by a caller-supplied count; this crate cannot sleep,
//! so the caller's `RegisterIo` owns any inter-read delay.

use crate::gpu::registers::RegisterIo;
use crate::mmu::ramin::Aperture;
use nv_rs_abi::NvStatus;

/// `GV11B` DMA address width in bits.
pub const DMA_BITS: u32 = 40;

const PRI_RINGMASTER_COMMAND: u32 = 0x12_004c;
const PRI_RINGMASTER_ENUMERATE_AND_START: u32 = 4;

const FB_NISO_FLUSH_SYSMEM_ADDR: u32 = 0x10_0c10;
const FB_MMU_CTRL: u32 = 0x10_0c80;
/// `NV_PFB_PRI_MMU_CTRL_PRI_FIFO_EMPTY_TRUE` (bit 15 = 1 when drained; `_FALSE` = 0).
const FB_MMU_CTRL_PRI_FIFO_EMPTY: u32 = 0x8000;
const FB_MMU_CTRL_PRI_FIFO_SPACE: u32 = 0x00ff_0000;
const FB_MMU_CTRL_ATOMIC_MODE_MASK: u32 = 0x0300_0000;
const FB_MMU_CTRL_SYS_NCOH_ATOMIC: u32 = 0x0800_0000;
const FB_MMU_CTRL_ATOMIC_MODE_RMW: u32 = 0x0200_0000;
const FB_MMU_INVALIDATE_PDB: u32 = 0x10_0cb8;
const FB_MMU_INVALIDATE: u32 = 0x10_0cbc;
const FB_MMU_INVALIDATE_ALL_VA: u32 = 0x1;
const FB_MMU_INVALIDATE_TRIGGER: u32 = 0x8000_0000;
const FB_MMU_DEBUG_WR: u32 = 0x10_0cc8;
const FB_MMU_DEBUG_RD: u32 = 0x10_0ccc;
const FB_PRI_MMU_PRIV_LEVEL_MASK: u32 = 0x10_0ce4;
const FB_HSHUB_NUM_ACTIVE_LTCS: u32 = 0x1f_bc20;
const FB_HSHUB_ATOMIC_MODE_RMW: u32 = 0x0200_0000;

const PDB_APERTURE_SYS_MEM: u32 = 0x2;
const FLUSH_ALIGN: u64 = 1 << 8;
const PAGE_ALIGN: u64 = 1 << 12;

/// nvgpu `gm20b_priv_ring_enable` retry count.
pub const PRIVRING_POLLS: u32 = 60;
/// Delay in microseconds between privring enumeration polls.
pub const PRIVRING_POLL_DELAY_US: u32 = 500;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    Io(NvStatus),
    Timeout,
    AddressRange,
    Alignment,
    VideoAperture,
}

impl From<NvStatus> for Error {
    fn from(status: NvStatus) -> Self {
        Self::Io(status)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Gv11bFbSysmem {
    pub flush_phys: u64,
    pub debug_wr_phys: u64,
    pub debug_rd_phys: u64,
    pub aperture: Aperture,
    pub priv_sec_en: bool,
}

impl Gv11bFbSysmem {
    /// Validates the sysmem aperture and alignment/range of every FB/MMU DMA
    /// address before any hardware register is written.
    pub fn validate(&self) -> Result<(), Error> {
        let aperture = sys_aperture(self.aperture)?;
        check_addr(self.flush_phys, FLUSH_ALIGN)?;
        check_addr(self.debug_wr_phys, PAGE_ALIGN)?;
        check_addr(self.debug_rd_phys, PAGE_ALIGN)?;
        if crate::gpu::gv11b_acr::is_pri_error(debug_buffer(self.debug_wr_phys, aperture))
            || crate::gpu::gv11b_acr::is_pri_error(debug_buffer(self.debug_rd_phys, aperture))
        {
            return Err(Error::AddressRange);
        }
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Gv11bFaultEntry {
    pub inst_lo: u32,
    pub inst_aperture: u8,
    pub inst_hi: u32,
    pub addr: u64,
    pub phys_aperture: u8,
    pub engine_id: u16,
    pub fault_type: u8,
    pub replayable: bool,
    pub client: u8,
}

fn check_addr(phys: u64, align: u64) -> Result<(), Error> {
    if phys >> DMA_BITS != 0 {
        return Err(Error::AddressRange);
    }
    if phys & (align - 1) != 0 {
        return Err(Error::Alignment);
    }
    Ok(())
}

fn sys_aperture(aperture: Aperture) -> Result<u32, Error> {
    match aperture {
        Aperture::Video => Err(Error::VideoAperture),
        Aperture::SystemCoherent => Ok(2),
        Aperture::SystemNoncoherent => Ok(3),
    }
}

fn read_checked<R: RegisterIo>(io: &mut R, reg: u32) -> Result<u32, Error> {
    let value = io.read32(reg)?;
    if crate::gpu::gv11b_acr::is_pri_error(value) {
        return Err(Error::Io(NvStatus(0xffff)));
    }
    Ok(value)
}

/// Reads `reg` up to `polls` times until `reg & mask` is non-zero (`set`)
/// or zero (`!set`).
fn poll<R: RegisterIo>(
    io: &mut R,
    reg: u32,
    mask: u32,
    set: bool,
    polls: u32,
) -> Result<(), Error> {
    for _ in 0..polls {
        if (read_checked(io, reg)? & mask != 0) == set {
            return Ok(());
        }
    }
    Err(Error::Timeout)
}

fn set_bits<R: RegisterIo>(io: &mut R, reg: u32, mask: u32, bits: u32) -> Result<(), Error> {
    let value = read_checked(io, reg)?;
    io.write32(reg, (value & !mask) | bits)?;
    Ok(())
}

/// Starts privring enumeration and waits for the command to clear, invoking
/// `delay(PRIVRING_POLL_DELAY_US)` between poll attempts.
pub fn privring_enumerate_with_delay<R: RegisterIo, D: FnMut(u32)>(
    io: &mut R,
    polls: u32,
    mut delay: D,
) -> Result<(), Error> {
    io.write32(PRI_RINGMASTER_COMMAND, PRI_RINGMASTER_ENUMERATE_AND_START)?;
    for i in 0..polls {
        if read_checked(io, PRI_RINGMASTER_COMMAND)? == 0 {
            return Ok(());
        }
        if i + 1 < polls {
            delay(PRIVRING_POLL_DELAY_US);
        }
    }
    Err(Error::Timeout)
}

/// Starts privring enumeration and waits for the command to clear.
pub fn privring_enumerate<R: RegisterIo>(io: &mut R, polls: u32) -> Result<(), Error> {
    privring_enumerate_with_delay(io, polls, |_| {})
}

/// `(addr >> 8) | aperture`; `addr` must already be 4 KiB aligned.
fn debug_buffer(phys: u64, aperture: u32) -> u32 {
    (phys >> 8) as u32 | aperture
}

/// Programs the sysmem flush page, MMU debug buffers and atomic RMW mode
/// (keeping `SYS_NCOH` atomic capability in L2 mode for both system apertures).
/// Every input is validated before the first register write.
pub fn fb_init_sysmem<R: RegisterIo>(io: &mut R, cfg: &Gv11bFbSysmem) -> Result<(), Error> {
    cfg.validate()?;
    let aperture = sys_aperture(cfg.aperture)?;

    io.write32(FB_NISO_FLUSH_SYSMEM_ADDR, (cfg.flush_phys >> 8) as u32)?;
    io.write32(FB_MMU_DEBUG_WR, debug_buffer(cfg.debug_wr_phys, aperture))?;
    io.write32(FB_MMU_DEBUG_RD, debug_buffer(cfg.debug_rd_phys, aperture))?;
    set_bits(
        io,
        FB_MMU_CTRL,
        FB_MMU_CTRL_ATOMIC_MODE_MASK | FB_MMU_CTRL_SYS_NCOH_ATOMIC,
        FB_MMU_CTRL_ATOMIC_MODE_RMW,
    )?;
    set_bits(
        io,
        FB_HSHUB_NUM_ACTIVE_LTCS,
        FB_HSHUB_ATOMIC_MODE_RMW,
        FB_HSHUB_ATOMIC_MODE_RMW,
    )?;
    if !cfg.priv_sec_en {
        io.write32(FB_PRI_MMU_PRIV_LEVEL_MASK, u32::MAX)?;
    }
    Ok(())
}

/// Waits for MMU PRI FIFO space, invalidates all VAs of a sysmem PDB, then
/// waits for the FIFO to drain. Each wait is bounded by `polls` reads.
pub fn mmu_invalidate_pdb_sysmem<R: RegisterIo>(
    io: &mut R,
    pdb_phys: u64,
    aperture: Aperture,
    polls: u32,
) -> Result<(), Error> {
    sys_aperture(aperture)?;
    check_addr(pdb_phys, PAGE_ALIGN)?;

    poll(io, FB_MMU_CTRL, FB_MMU_CTRL_PRI_FIFO_SPACE, true, polls)?;
    io.write32(
        FB_MMU_INVALIDATE_PDB,
        ((pdb_phys >> 12) << 4) as u32 | PDB_APERTURE_SYS_MEM,
    )?;
    io.write32(
        FB_MMU_INVALIDATE,
        FB_MMU_INVALIDATE_ALL_VA | FB_MMU_INVALIDATE_TRIGGER,
    )?;
    poll(io, FB_MMU_CTRL, FB_MMU_CTRL_PRI_FIFO_EMPTY, true, polls)
}

/// Decodes one `gmmu_fault_buf_entry` (32 bytes, eight words).
pub fn decode_gv11b_fault_entry(words: [u32; 8]) -> Gv11bFaultEntry {
    Gv11bFaultEntry {
        inst_lo: words[0] & 0xffff_f000,
        inst_aperture: ((words[0] >> 8) & 3) as u8,
        inst_hi: words[1],
        addr: ((words[3] as u64) << 32) | (words[2] & 0xffff_f000) as u64,
        phys_aperture: (words[2] & 3) as u8,
        engine_id: (words[6] & 0x1ff) as u16,
        fault_type: (words[7] & 0x1f) as u8,
        replayable: words[7] & 0x80 != 0,
        client: ((words[7] >> 8) & 0x7f) as u8,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const LOG_LEN: usize = 16;

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum Op {
        R(u32),
        W(u32, u32),
    }

    /// Register mock: a flat value per offset, an op log, and an optional
    /// number of reads of `busy_reg` that return `busy_value` first.
    struct Mock {
        regs: [(u32, u32); 8],
        log: [Option<Op>; LOG_LEN],
        len: usize,
        busy_reg: u32,
        busy_value: u32,
        busy_reads: u32,
        fail_write: Option<u32>,
    }

    impl Mock {
        fn new() -> Self {
            Self {
                regs: [(0, 0); 8],
                log: [None; LOG_LEN],
                len: 0,
                busy_reg: 0,
                busy_value: 0,
                busy_reads: 0,
                fail_write: None,
            }
        }

        fn with(mut self, reg: u32, value: u32) -> Self {
            self.store(reg, value);
            self
        }

        fn busy(mut self, reg: u32, value: u32, reads: u32) -> Self {
            self.busy_reg = reg;
            self.busy_value = value;
            self.busy_reads = reads;
            self
        }

        fn slot(&mut self, reg: u32) -> &mut (u32, u32) {
            let i = self
                .regs
                .iter()
                .position(|&(r, _)| r == reg || r == 0)
                .unwrap();
            self.regs[i].0 = reg;
            &mut self.regs[i]
        }

        fn store(&mut self, reg: u32, value: u32) {
            self.slot(reg).1 = value;
        }

        fn push(&mut self, op: Op) {
            self.log[self.len] = Some(op);
            self.len += 1;
        }

        fn ops(&self) -> &[Option<Op>] {
            &self.log[..self.len]
        }

        fn writes(&self) -> usize {
            self.ops()
                .iter()
                .filter(|op| matches!(op, Some(Op::W(..))))
                .count()
        }
    }

    impl RegisterIo for Mock {
        fn read32(&mut self, offset: u32) -> Result<u32, NvStatus> {
            self.push(Op::R(offset));
            if offset == self.busy_reg && self.busy_reads > 0 {
                self.busy_reads -= 1;
                return Ok(self.busy_value);
            }
            Ok(self.slot(offset).1)
        }

        fn write32(&mut self, offset: u32, value: u32) -> Result<(), NvStatus> {
            if self.fail_write == Some(offset) {
                return Err(NvStatus(0x65));
            }
            self.push(Op::W(offset, value));
            if offset != PRI_RINGMASTER_COMMAND && offset != FB_MMU_INVALIDATE {
                self.store(offset, value);
            }
            Ok(())
        }
    }

    type Mutate = fn(&mut Gv11bFbSysmem);

    fn sysmem(aperture: Aperture, priv_sec_en: bool) -> Gv11bFbSysmem {
        Gv11bFbSysmem {
            flush_phys: 0xff_ffff_ff00,
            debug_wr_phys: 0x12_3456_7000,
            debug_rd_phys: 0xab_cdef_0000,
            aperture,
            priv_sec_en,
        }
    }

    #[test]
    fn gv11b_privring_writes_enumerate_and_polls_until_clear() {
        let mut io = Mock::new().busy(PRI_RINGMASTER_COMMAND, 4, 2);
        assert_eq!(privring_enumerate(&mut io, PRIVRING_POLLS), Ok(()));
        assert_eq!(
            io.ops(),
            &[
                Some(Op::W(0x12_004c, 4)),
                Some(Op::R(0x12_004c)),
                Some(Op::R(0x12_004c)),
                Some(Op::R(0x12_004c)),
            ]
        );
    }

    #[test]
    fn gv11b_privring_times_out_after_bounded_polls() {
        let mut io = Mock::new().busy(PRI_RINGMASTER_COMMAND, 4, u32::MAX);
        assert_eq!(privring_enumerate(&mut io, 3), Err(Error::Timeout));
        assert_eq!(io.len, 4);
        let mut io = Mock::new();
        assert_eq!(privring_enumerate(&mut io, 0), Err(Error::Timeout));
    }

    #[test]
    fn gv11b_privring_delay_behavior_on_clear_multipoll_and_timeout() {
        // Immediate clear performs zero delays.
        let mut io = Mock::new();
        let mut delays = [0u32; 8];
        let mut n = 0usize;
        assert_eq!(
            privring_enumerate_with_delay(&mut io, PRIVRING_POLLS, |us| {
                delays[n] = us;
                n += 1;
            }),
            Ok(())
        );
        assert_eq!(n, 0);

        // Multi-poll clear delays 500 us between attempts, not after the final clearing read.
        let mut io = Mock::new().busy(PRI_RINGMASTER_COMMAND, 4, 2);
        let mut n = 0usize;
        assert_eq!(
            privring_enumerate_with_delay(&mut io, PRIVRING_POLLS, |us| {
                delays[n] = us;
                n += 1;
            }),
            Ok(())
        );
        assert_eq!(
            &delays[..n],
            &[PRIVRING_POLL_DELAY_US, PRIVRING_POLL_DELAY_US]
        );

        // Timeout remains bounded and does not delay after the final exhausted poll.
        let mut io = Mock::new().busy(PRI_RINGMASTER_COMMAND, 4, u32::MAX);
        let mut n = 0usize;
        assert_eq!(
            privring_enumerate_with_delay(&mut io, 3, |us| {
                delays[n] = us;
                n += 1;
            }),
            Err(Error::Timeout)
        );
        assert_eq!(io.len, 4);
        assert_eq!(
            &delays[..n],
            &[PRIVRING_POLL_DELAY_US, PRIVRING_POLL_DELAY_US]
        );
    }

    #[test]
    fn gv11b_privring_never_touches_legacy_registers() {
        let mut io = Mock::new();
        privring_enumerate(&mut io, 1).unwrap();
        assert!(io.ops().iter().all(|op| !matches!(
            op,
            Some(Op::W(0x12_00a8, _) | Op::W(0x12_2204, _) | Op::R(0x12_2204))
        )));
    }

    #[test]
    fn gv11b_fb_init_noncoherent_without_privsec() {
        let mut io = Mock::new()
            .with(FB_MMU_CTRL, 0x0900_1800)
            .with(FB_HSHUB_NUM_ACTIVE_LTCS, 0x0000_0002);
        fb_init_sysmem(&mut io, &sysmem(Aperture::SystemNoncoherent, false)).unwrap();
        assert_eq!(
            io.ops(),
            &[
                Some(Op::W(0x10_0c10, 0xffff_ffff)),
                Some(Op::W(0x10_0cc8, 0x1234_5673)),
                Some(Op::W(0x10_0ccc, 0xabcd_ef03)),
                Some(Op::R(0x10_0c80)),
                Some(Op::W(0x10_0c80, 0x0200_1800)),
                Some(Op::R(0x1f_bc20)),
                Some(Op::W(0x1f_bc20, 0x0200_0002)),
                Some(Op::W(0x10_0ce4, u32::MAX)),
            ]
        );
    }

    #[test]
    fn gv11b_fb_init_coherent_with_privsec_skips_priv_level_mask() {
        let mut io = Mock::new().with(FB_MMU_CTRL, 0x0b00_0000);
        fb_init_sysmem(&mut io, &sysmem(Aperture::SystemCoherent, true)).unwrap();
        assert_eq!(io.ops()[1], Some(Op::W(0x10_0cc8, 0x1234_5672)));
        assert_eq!(io.ops()[2], Some(Op::W(0x10_0ccc, 0xabcd_ef02)));
        assert_eq!(io.ops()[4], Some(Op::W(0x10_0c80, 0x0200_0000)));
        assert_eq!(io.writes(), 5);
        assert!(!io.ops().contains(&Some(Op::W(0x10_0ce4, u32::MAX))));
    }

    #[test]
    fn gv11b_fb_init_rejects_bad_inputs_before_any_write() {
        let cases: [(Mutate, Error); 7] = [
            (|c| c.aperture = Aperture::Video, Error::VideoAperture),
            (|c| c.flush_phys = 1 << 40, Error::AddressRange),
            (|c| c.flush_phys = 0x1080, Error::Alignment),
            (|c| c.debug_wr_phys = !0xfff, Error::AddressRange),
            (|c| c.debug_wr_phys = 0x1100, Error::Alignment),
            (|c| c.debug_rd_phys = 1 << 40, Error::AddressRange),
            (|c| c.debug_rd_phys = 0x800, Error::Alignment),
        ];
        for (mutate, err) in cases {
            let mut cfg = sysmem(Aperture::SystemNoncoherent, false);
            mutate(&mut cfg);
            let mut io = Mock::new();
            assert_eq!(fb_init_sysmem(&mut io, &cfg), Err(err));
            assert_eq!(io.len, 0);
        }
    }

    #[test]
    fn gv11b_fb_init_propagates_io_error() {
        let mut io = Mock::new();
        io.fail_write = Some(FB_MMU_DEBUG_RD);
        assert_eq!(
            fb_init_sysmem(&mut io, &sysmem(Aperture::SystemCoherent, false)),
            Err(Error::Io(NvStatus(0x65)))
        );
        assert_eq!(io.writes(), 2);
    }

    #[test]
    fn gv11b_fb_set_bits_rejects_pri_errors_without_writeback() {
        for reg in [FB_MMU_CTRL, FB_HSHUB_NUM_ACTIVE_LTCS] {
            for bad in [0xffff_ffffu32, 0xbad0_0001] {
                let mut io = Mock::new().with(reg, bad);
                assert_eq!(
                    fb_init_sysmem(&mut io, &sysmem(Aperture::SystemCoherent, false)),
                    Err(Error::Io(NvStatus(0xffff)))
                );
                assert!(
                    !io.ops()
                        .iter()
                        .any(|op| matches!(op, Some(Op::W(r, _)) if *r == reg)),
                    "PRI fault 0x{bad:08x} on 0x{reg:06x} must not emit writeback"
                );
            }
        }
    }

    #[test]
    fn gv11b_invalidate_uses_sysmem_target_for_both_coherence_modes() {
        for aperture in [Aperture::SystemCoherent, Aperture::SystemNoncoherent] {
            let mut io =
                Mock::new()
                    .with(FB_MMU_CTRL, 0x0001_8000)
                    .busy(FB_MMU_CTRL, 0x0001_0000, 2);
            mmu_invalidate_pdb_sysmem(&mut io, 0xff_ffff_f000, aperture, 4).unwrap();
            assert_eq!(
                io.ops(),
                &[
                    Some(Op::R(0x10_0c80)),
                    Some(Op::W(0x10_0cb8, 0xffff_fff2)),
                    Some(Op::W(0x10_0cbc, 0x8000_0001)),
                    Some(Op::R(0x10_0c80)),
                    Some(Op::R(0x10_0c80)),
                ]
            );
        }
    }

    #[test]
    fn gv11b_invalidate_encodes_low_pdb_and_never_writes_hi() {
        let mut io = Mock::new().with(FB_MMU_CTRL, 0x0001_8000);
        mmu_invalidate_pdb_sysmem(&mut io, 0x1_2345_6000, Aperture::SystemCoherent, 1).unwrap();
        assert_eq!(io.ops()[1], Some(Op::W(0x10_0cb8, 0x0123_4562)));
        assert!(io
            .ops()
            .iter()
            .all(|op| !matches!(op, Some(Op::W(0x10_0cec, _)))));
    }

    #[test]
    fn gv11b_invalidate_rejects_bad_pdb_and_times_out() {
        let mut io = Mock::new();
        let r = mmu_invalidate_pdb_sysmem(&mut io, 0x1000, Aperture::Video, 1);
        assert_eq!(r, Err(Error::VideoAperture));
        let r = mmu_invalidate_pdb_sysmem(&mut io, 1 << 40, Aperture::SystemCoherent, 1);
        assert_eq!(r, Err(Error::AddressRange));
        let r = mmu_invalidate_pdb_sysmem(&mut io, 0x1800, Aperture::SystemCoherent, 1);
        assert_eq!(r, Err(Error::Alignment));
        assert_eq!(io.len, 0);

        let mut io = Mock::new().busy(FB_MMU_CTRL, 0x00ff_0000, u32::MAX);
        let r = mmu_invalidate_pdb_sysmem(&mut io, 0x1000, Aperture::SystemNoncoherent, 5);
        assert_eq!(r, Err(Error::Timeout));
        assert_eq!(io.len, 8);
        assert_eq!(io.writes(), 2);
    }

    #[test]
    fn gv11b_invalidate_waits_for_fifo_space_before_any_write() {
        let mut io = Mock::new()
            .with(FB_MMU_CTRL, 0x0001_8000)
            .busy(FB_MMU_CTRL, 0xff00_7fff, 2);
        mmu_invalidate_pdb_sysmem(&mut io, 0x1000, Aperture::SystemCoherent, 3).unwrap();
        assert_eq!(
            &io.ops()[..4],
            &[
                Some(Op::R(0x10_0c80)),
                Some(Op::R(0x10_0c80)),
                Some(Op::R(0x10_0c80)),
                Some(Op::W(0x10_0cb8, 0x12)),
            ]
        );

        let mut io = Mock::new().busy(FB_MMU_CTRL, 0xff00_7fff, u32::MAX);
        let r = mmu_invalidate_pdb_sysmem(&mut io, 0x1000, Aperture::SystemCoherent, 3);
        assert_eq!(r, Err(Error::Timeout));
        assert_eq!(io.len, 3);
        assert_eq!(io.writes(), 0);
    }

    #[test]
    fn gv11b_privring_rejects_pri_errors_immediately() {
        for bad in [0xbad0_0001u32, u32::MAX] {
            let mut io = Mock::new().busy(PRI_RINGMASTER_COMMAND, bad, 1);
            let mut delays = 0u32;
            assert_eq!(
                privring_enumerate_with_delay(&mut io, PRIVRING_POLLS, |_| delays += 1),
                Err(Error::Io(NvStatus(0xffff)))
            );
            assert_eq!(delays, 0);
            assert_eq!(
                io.ops(),
                &[
                    Some(Op::W(
                        PRI_RINGMASTER_COMMAND,
                        PRI_RINGMASTER_ENUMERATE_AND_START
                    )),
                    Some(Op::R(PRI_RINGMASTER_COMMAND)),
                ]
            );
        }
    }

    #[test]
    fn gv11b_invalidate_rejects_pri_errors_in_poll() {
        for bad in [0xbad0_0001u32, 0xbad0_8000u32, u32::MAX] {
            let mut io = Mock::new().with(FB_MMU_CTRL, bad);
            assert_eq!(
                mmu_invalidate_pdb_sysmem(&mut io, 0x1000, Aperture::SystemCoherent, 4),
                Err(Error::Io(NvStatus(0xffff)))
            );
            assert_eq!(io.ops(), &[Some(Op::R(FB_MMU_CTRL))]);
        }
    }

    #[test]
    fn gv11b_invalidate_ignores_other_mmu_ctrl_bits() {
        let mut io = Mock::new().with(FB_MMU_CTRL, 0x0203_f800);
        assert_eq!(
            mmu_invalidate_pdb_sysmem(&mut io, 0x1000, Aperture::SystemCoherent, 1),
            Ok(())
        );
    }

    #[test]
    fn gv11b_fault_entry_decodes_every_field() {
        let e = decode_gv11b_fault_entry([
            0xabcd_e3ff,
            0x0000_00ff,
            0x1234_5fff,
            0x0000_0042,
            0xdead_beef,
            0xcafe_f00d,
            0xffff_fe1f,
            0xffff_c0bf,
        ]);
        assert_eq!(
            e,
            Gv11bFaultEntry {
                inst_lo: 0xabcd_e000,
                inst_aperture: 3,
                inst_hi: 0xff,
                addr: 0x42_1234_5000,
                phys_aperture: 3,
                engine_id: 0x1f,
                fault_type: 0x1f,
                replayable: true,
                client: 0x40,
            }
        );
    }

    #[test]
    fn gv11b_fault_entry_keeps_ninth_engine_bit_and_clears_flags() {
        let e = decode_gv11b_fault_entry([0x0000_0200, 0, 0x0000_0002, 0, 0, 0, 0x100, 0x7f45]);
        assert_eq!(e.inst_lo, 0);
        assert_eq!(e.inst_aperture, 2);
        assert_eq!(e.addr, 0);
        assert_eq!(e.phys_aperture, 2);
        assert_eq!(e.engine_id, 0x100);
        assert_eq!(e.fault_type, 5);
        assert!(!e.replayable);
        assert_eq!(e.client, 0x7f);
    }

    #[test]
    fn gv11b_sysmem_rejects_pri_fault_alias_debug_buffers() {
        let base = Gv11bFbSysmem {
            flush_phys: 0x1_0000_1000,
            debug_wr_phys: 0x1_0000_2000,
            debug_rd_phys: 0x1_0000_3000,
            aperture: Aperture::SystemCoherent,
            priv_sec_en: true,
        };
        assert_eq!(base.validate(), Ok(()));
        for bad in [0xba_d000_0000u64, 0xba_dfff_f000] {
            for ap in [Aperture::SystemCoherent, Aperture::SystemNoncoherent] {
                let wr_bad = Gv11bFbSysmem {
                    debug_wr_phys: bad,
                    aperture: ap,
                    ..base
                };
                assert_eq!(wr_bad.validate(), Err(Error::AddressRange));
                let rd_bad = Gv11bFbSysmem {
                    debug_rd_phys: bad,
                    aperture: ap,
                    ..base
                };
                assert_eq!(rd_bad.validate(), Err(Error::AddressRange));
            }
        }
        for ok in [0xba_cfff_f000u64, 0xba_e000_0000] {
            let valid = Gv11bFbSysmem {
                debug_wr_phys: ok,
                debug_rd_phys: ok,
                ..base
            };
            assert_eq!(valid.validate(), Ok(()));
        }
    }

    #[test]
    fn gv11b_fault_entry_zero_is_all_zero() {
        let e = decode_gv11b_fault_entry([0; 8]);
        assert_eq!(
            e,
            Gv11bFaultEntry {
                inst_lo: 0,
                inst_aperture: 0,
                inst_hi: 0,
                addr: 0,
                phys_aperture: 0,
                engine_id: 0,
                fault_type: 0,
                replayable: false,
                client: 0,
            }
        );
    }
}
