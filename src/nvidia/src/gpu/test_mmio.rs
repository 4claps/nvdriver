//! Shared test-only BAR0 MMIO mock implementing [`RegisterIo`] with scripted
//! read/write sequences, persistent fault injection, read-only registers,
//! write-1-to-clear (W1C) bitmasks, and access/delay logs.

extern crate std;

use super::registers::RegisterIo;
use nv_rs_abi::NvStatus;
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::vec::Vec;

/// Scriptable BAR0 MMIO mock for unit tests across `gpu::*`.
///
/// Precedence rules:
/// - **Reads (`rd32` / `RegisterIo::read32`)**:
///   1. Appends `reg` to `self.reads`.
///   2. Pops the front of `self.read_seqs[reg]` if non-empty.
///   3. Otherwise returns `Err(status)` if `fail_reads(reg, status)` is active.
///   4. Otherwise returns `Ok(self.get(reg))` (`self.regs[reg]` or `self.default_read`).
/// - **Writes (`wr32` / `RegisterIo::write32`)**:
///   1. Appends `(reg, val)` to `self.writes`.
///   2. Pops the front of `self.write_seqs[reg]` if non-empty; on `Err(e)`, returns
///      `Err(e)` without mutating `self.regs`.
///   3. Otherwise, if `fail_writes(reg, status)` is active, returns `Err(status)`
///      without mutating `self.regs`.
///   4. If `reg` is in `self.read_only_regs`, silently drops the write (`Ok(())`)
///      without mutating `self.regs`.
///   5. If `reg` has a W1C mask in `self.w1c_masks`, clears bits in `mask` where
///      `val` has `1` and updates non-mask bits from `val`; otherwise stores `val`.
#[derive(Clone, Debug, Default)]
pub(crate) struct MockBar0 {
    pub(crate) regs: BTreeMap<u32, u32>,
    pub(crate) default_read: u32,
    pub(crate) writes: Vec<(u32, u32)>,
    pub(crate) reads: Vec<u32>,
    pub(crate) delays_us: Vec<u32>,
    pub(crate) read_seqs: BTreeMap<u32, VecDeque<Result<u32, NvStatus>>>,
    pub(crate) write_seqs: BTreeMap<u32, VecDeque<Result<(), NvStatus>>>,
    pub(crate) read_only_regs: BTreeSet<u32>,
    pub(crate) w1c_masks: BTreeMap<u32, u32>,
    persistent_read_errs: BTreeMap<u32, NvStatus>,
    persistent_write_errs: BTreeMap<u32, NvStatus>,
}

impl MockBar0 {
    /// Creates an empty `MockBar0` whose unpopulated registers read as `0`.
    pub(crate) fn new() -> Self {
        Self::default()
    }

    /// Sets the fallback value returned for registers absent from `self.regs`.
    pub(crate) fn with_default(mut self, default_read: u32) -> Self {
        self.default_read = default_read;
        self
    }

    /// Sets the backing register value for `reg` without logging a write.
    pub(crate) fn set(&mut self, reg: u32, val: u32) -> &mut Self {
        self.regs.insert(reg, val);
        self
    }

    /// Reads the current backing register value for `reg` (or `default_read`)
    /// without logging a read or consuming scripted sequences.
    pub(crate) fn get(&self, reg: u32) -> u32 {
        self.regs.get(&reg).copied().unwrap_or(self.default_read)
    }

    /// Marks `reg` as read-only / PRIV-locked: writes succeed (`Ok(())`) and are
    /// logged in `self.writes`, but `self.regs` is left unchanged.
    pub(crate) fn set_read_only(&mut self, reg: u32) -> &mut Self {
        self.read_only_regs.insert(reg);
        self
    }

    /// Configures a write-1-to-clear bitmask for `reg`.
    ///
    /// Bits set in `mask` are cleared when written with `1` and preserved when
    /// written with `0`; bits clear in `mask` behave as normal read-write bits.
    pub(crate) fn set_w1c(&mut self, reg: u32, mask: u32) -> &mut Self {
        self.w1c_masks.insert(reg, mask);
        self
    }

    /// Appends one scripted read result to the FIFO queue for `reg`.
    pub(crate) fn push_read(&mut self, reg: u32, res: Result<u32, NvStatus>) -> &mut Self {
        self.read_seqs.entry(reg).or_default().push_back(res);
        self
    }

    /// Appends a slice of `Ok(val)` read results to the FIFO queue for `reg`.
    pub(crate) fn push_reads(&mut self, reg: u32, vals: &[u32]) -> &mut Self {
        let q = self.read_seqs.entry(reg).or_default();
        for &v in vals {
            q.push_back(Ok(v));
        }
        self
    }

    /// Appends a one-shot write error to the FIFO queue for `reg`.
    pub(crate) fn push_write_err(&mut self, reg: u32, err: NvStatus) -> &mut Self {
        self.write_seqs.entry(reg).or_default().push_back(Err(err));
        self
    }

    /// Configures a persistent read error for `reg` once any queued `read_seqs`
    /// entries for `reg` are exhausted.
    pub(crate) fn fail_reads(&mut self, reg: u32, err: NvStatus) -> &mut Self {
        self.persistent_read_errs.insert(reg, err);
        self
    }

    /// Configures a persistent write error for `reg` once any queued `write_seqs`
    /// entries for `reg` are exhausted.
    pub(crate) fn fail_writes(&mut self, reg: u32, err: NvStatus) -> &mut Self {
        self.persistent_write_errs.insert(reg, err);
        self
    }

    /// Performs a logged 32-bit BAR0 read.
    pub(crate) fn rd32(&mut self, reg: u32) -> Result<u32, NvStatus> {
        self.reads.push(reg);
        if let Some(res) = self.read_seqs.get_mut(&reg).and_then(VecDeque::pop_front) {
            return res;
        }
        if let Some(&err) = self.persistent_read_errs.get(&reg) {
            return Err(err);
        }
        Ok(self.get(reg))
    }

    /// Performs a logged 32-bit BAR0 write.
    pub(crate) fn wr32(&mut self, reg: u32, val: u32) -> Result<(), NvStatus> {
        self.writes.push((reg, val));
        if let Some(res) = self.write_seqs.get_mut(&reg).and_then(VecDeque::pop_front) {
            res?;
        } else if let Some(&err) = self.persistent_write_errs.get(&reg) {
            return Err(err);
        }
        if self.read_only_regs.contains(&reg) {
            return Ok(());
        }
        if let Some(&mask) = self.w1c_masks.get(&reg) {
            let cur = self.get(reg);
            let next = ((cur & !val) & mask) | (val & !mask);
            self.regs.insert(reg, next);
        } else {
            self.regs.insert(reg, val);
        }
        Ok(())
    }

    /// Records a delay request (in microseconds) in `self.delays_us`.
    pub(crate) fn delay_us(&mut self, us: u32) {
        self.delays_us.push(us);
    }

    /// Returns all values written to `reg`, in chronological order.
    pub(crate) fn writes_to(&self, reg: u32) -> Vec<u32> {
        self.writes
            .iter()
            .filter_map(|&(r, v)| (r == reg).then_some(v))
            .collect()
    }

    /// Returns the most recent value written to `reg`, if any.
    pub(crate) fn last_write(&self, reg: u32) -> Option<u32> {
        self.writes
            .iter()
            .rev()
            .find_map(|&(r, v)| (r == reg).then_some(v))
    }

    /// Clears `self.writes`, `self.reads`, and `self.delays_us` without altering
    /// register values, queues, or fault rules.
    pub(crate) fn clear_logs(&mut self) {
        self.writes.clear();
        self.reads.clear();
        self.delays_us.clear();
    }
}

impl RegisterIo for MockBar0 {
    fn read32(&mut self, offset: u32) -> Result<u32, NvStatus> {
        self.rd32(offset)
    }

    fn write32(&mut self, offset: u32, value: u32) -> Result<(), NvStatus> {
        self.wr32(offset, value)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu::stage::GPU_IS_LOST;
    use crate::rmapi::status::INVALID_STATE;
    use std::vec;

    #[test]
    fn defaults_rw_logs_and_register_io_trait() {
        let mut bar0 = MockBar0::new().with_default(0xbadf_1100);
        assert_eq!(bar0.get(0x100), 0xbadf_1100);
        assert_eq!(bar0.read32(0x100), Ok(0xbadf_1100));

        bar0.set(0x200, 0x1122_3344);
        assert_eq!(bar0.read32(0x200), Ok(0x1122_3344));

        bar0.write32(0x200, 0x5566_7788).unwrap();
        bar0.write32(0x204, 0x99aa_bbcc).unwrap();
        bar0.write32(0x200, 0x0000_0001).unwrap();
        bar0.delay_us(10);
        bar0.delay_us(25);

        assert_eq!(bar0.get(0x200), 0x0000_0001);
        assert_eq!(bar0.reads, vec![0x100, 0x200]);
        assert_eq!(bar0.writes_to(0x200), vec![0x5566_7788, 0x0000_0001]);
        assert_eq!(bar0.last_write(0x200), Some(0x0000_0001));
        assert_eq!(bar0.last_write(0x300), None);
        assert_eq!(bar0.delays_us, vec![10, 25]);

        bar0.clear_logs();
        assert!(bar0.reads.is_empty());
        assert!(bar0.writes.is_empty());
        assert!(bar0.delays_us.is_empty());
        // Backing register contents survive clear_logs().
        assert_eq!(bar0.get(0x200), 0x0000_0001);
    }

    #[test]
    fn read_sequences_fall_back_to_backing_and_persistent_faults() {
        const REG_SEQ: u32 = 0x400;
        const REG_PERSIST: u32 = 0x404;

        let mut bar0 = MockBar0::new();
        bar0.set(REG_SEQ, 0xdead)
            .push_reads(REG_SEQ, &[1, 2])
            .push_read(REG_SEQ, Err(INVALID_STATE))
            .push_read(REG_SEQ, Ok(0xbadf_5040));

        assert_eq!(bar0.rd32(REG_SEQ), Ok(1));
        assert_eq!(bar0.rd32(REG_SEQ), Ok(2));
        assert_eq!(bar0.rd32(REG_SEQ), Err(INVALID_STATE));
        assert_eq!(bar0.rd32(REG_SEQ), Ok(0xbadf_5040));
        // Sequence drained: falls back to `regs` value.
        assert_eq!(bar0.rd32(REG_SEQ), Ok(0xdead));
        assert_eq!(bar0.rd32(REG_SEQ), Ok(0xdead));

        // Scripted prefix followed by persistent read error.
        bar0.push_read(REG_PERSIST, Ok(0x42))
            .fail_reads(REG_PERSIST, GPU_IS_LOST);
        assert_eq!(bar0.rd32(REG_PERSIST), Ok(0x42));
        assert_eq!(bar0.rd32(REG_PERSIST), Err(GPU_IS_LOST));
        assert_eq!(bar0.rd32(REG_PERSIST), Err(GPU_IS_LOST));
    }

    #[test]
    fn write_faults_log_attempts_without_mutating_backing_state() {
        const REG_ONCE: u32 = 0x500;
        const REG_PERSIST: u32 = 0x504;

        let mut bar0 = MockBar0::new();
        bar0.set(REG_ONCE, 0x10)
            .push_write_err(REG_ONCE, INVALID_STATE);
        assert_eq!(bar0.wr32(REG_ONCE, 0x20), Err(INVALID_STATE));
        assert_eq!(bar0.get(REG_ONCE), 0x10);
        // Subsequent write succeeds and updates backing state.
        assert_eq!(bar0.wr32(REG_ONCE, 0x30), Ok(()));
        assert_eq!(bar0.get(REG_ONCE), 0x30);
        assert_eq!(bar0.writes_to(REG_ONCE), vec![0x20, 0x30]);

        bar0.set(REG_PERSIST, 0xaa)
            .fail_writes(REG_PERSIST, GPU_IS_LOST);
        assert_eq!(bar0.wr32(REG_PERSIST, 0xbb), Err(GPU_IS_LOST));
        assert_eq!(bar0.wr32(REG_PERSIST, 0xcc), Err(GPU_IS_LOST));
        assert_eq!(bar0.get(REG_PERSIST), 0xaa);
        assert_eq!(bar0.writes_to(REG_PERSIST), vec![0xbb, 0xcc]);
    }

    #[test]
    fn read_only_regs_drop_writes_silently_and_w1c_clears_masked_bits() {
        const REG_RO: u32 = 0x600;
        const REG_PURE_W1C: u32 = 0x604;
        const REG_MIXED_W1C: u32 = 0x608;

        let mut bar0 = MockBar0::new();
        bar0.set(REG_RO, 0x1234_5678).set_read_only(REG_RO);
        assert_eq!(bar0.wr32(REG_RO, 0xffff_ffff), Ok(()));
        assert_eq!(bar0.get(REG_RO), 0x1234_5678);
        assert_eq!(bar0.last_write(REG_RO), Some(0xffff_ffff));

        // Pure W1C register (all 32 bits W1C).
        bar0.set(REG_PURE_W1C, 0b1011)
            .set_w1c(REG_PURE_W1C, u32::MAX);
        bar0.wr32(REG_PURE_W1C, 0b0010).unwrap();
        assert_eq!(bar0.get(REG_PURE_W1C), 0b1001);
        bar0.wr32(REG_PURE_W1C, 0b1100).unwrap();
        assert_eq!(bar0.get(REG_PURE_W1C), 0b0001);

        // Mixed register: low 8 bits are W1C status, upper 24 bits are RW control.
        bar0.set(REG_MIXED_W1C, 0x0000_0105)
            .set_w1c(REG_MIXED_W1C, 0x0000_00ff);
        bar0.wr32(REG_MIXED_W1C, 0x0000_0201).unwrap();
        assert_eq!(bar0.get(REG_MIXED_W1C), 0x0000_0204);
    }
}
