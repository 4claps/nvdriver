//! GP100 (Tesla P100) PMU RTOS, stage 1: the pure decisions of the opt-in path that boots
//! NVIDIA's signed 580 PMU firmware on the PMU after the 580 HS ACR ran there, reads its first
//! message and sends no command (module parameter `gp100_pmu_rtos`, default off).
//!
//! Here: the voltage-PWM watchdog (snapshot, per-card duty cap, verdicts, the restore writes in
//! Nouveau `gk104_volt_set` order), the ACR descriptor gate, the classification of the first
//! message (framebuffer queues as on GP107/GV100, or Nouveau gm20b's DMEM queues), the PMU
//! argument block and the PMU instance block that maps the ACR code and the RTOS surface. The
//! kernel side (`kernel/gp100_pmu.rs`) does the register and memory access and the notes.
use super::pmu_fbq::{self, InitMessage};
use super::pmu_ls_start::{Arguments, ARGUMENT_BYTES, DMA_INDEX_VIRTUAL};

/// Bytes of each of the shadow and the protected region (as GP107's PMU path): the three clients
/// (GPCCS, FECS, PMU 0x2d000) fit below it, and it is a multiple of the ACR's 0x40000 alignment.
pub const REGION_BYTES: u32 = 0x10_0000;

/// The voltage PWM registers: channel 0 period/duty, channel 1 period/duty. On the P100 the
/// duty of channel 1 (0x2034c) follows the core clock; channel 0 stays constant.
pub const PWM: [u32; 4] = [0x20340, 0x20344, 0x20348, 0x2034c];
/// Bit 31 of a duty register: the trigger Nouveau's gk104_volt_set writes with the duty.
pub const PWM_TRIGGER: u32 = 0x8000_0000;
const DUTY_MASK: u32 = 0x7fff_ffff;

/// The highest 0x2034c duty this driver itself may ever write on the card at this PCI address
/// (the duty NVIDIA's driver uses up to 810 MHz on that card: card 0a 62, card 09 68). Any other
/// address gets the lower of the two.
pub fn duty_cap(domain: u16, bus: u8, device: u8, function: u8) -> u32 {
    match (domain, bus, device, function) {
        (0, 0x09, 0, 0) => 68,
        (0, 0x0a, 0, 0) => 62,
        // 01:00.0 / 02:00.0: stock's rail 1 at 810 MHz, 718.75 / 731.25 mV, at period 160
        (0, 0x01, 0, 0) => 67,
        (0, 0x02, 0, 0) => 69,
        _ => 62,
    }
}

/// The four PWM words.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Pwm(pub [u32; 4]);

/// Why a PWM reading is refused against the snapshot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Trip {
    /// A period (0x20340 or 0x20348) changed.
    Period(usize),
    /// The channel 0 duty (0x20344) changed.
    Channel0Duty,
    /// The channel 1 duty (0x2034c) rose above the snapshot.
    DutyRose,
    /// The channel 1 duty is above the card's cap.
    AboveCap,
}

impl Trip {
    /// Note value: 1 + period index (1 or 3), 2 channel 0 duty, 4 duty rose, 5 above cap.
    pub const fn code(self) -> u32 {
        match self {
            Self::Period(index) => 1 + index as u32,
            Self::Channel0Duty => 2,
            Self::DutyRose => 4,
            Self::AboveCap => 5,
        }
    }
}

impl Pwm {
    pub const fn duty1(&self) -> u32 {
        self.0[3] & DUTY_MASK
    }

    /// The watchdog test of a reading against this snapshot and the cap. The trigger bit of a
    /// duty is ignored (a pending latch of the same duty is no change).
    pub fn check(&self, now: &Pwm, cap: u32) -> Result<(), Trip> {
        for index in [0, 2] {
            if now.0[index] != self.0[index] {
                return Err(Trip::Period(index));
            }
        }
        if now.0[1] & DUTY_MASK != self.0[1] & DUTY_MASK {
            return Err(Trip::Channel0Duty);
        }
        if now.duty1() > cap {
            return Err(Trip::AboveCap);
        }
        if now.duty1() > self.duty1() {
            return Err(Trip::DutyRose);
        }
        Ok(())
    }

    /// The writes that put this snapshot back, as Nouveau gk104_volt_set does for channel 0
    /// (period, then the duty with the trigger bit), for both channels. Refused when the channel
    /// 1 duty is above the cap: the driver never writes such a duty.
    pub fn restore_writes(&self, cap: u32) -> Option<[(u32, u32); 4]> {
        if self.duty1() > cap {
            return None;
        }
        Some([
            (PWM[0], self.0[0]),
            (PWM[1], PWM_TRIGGER | (self.0[1] & DUTY_MASK)),
            (PWM[2], self.0[2]),
            (PWM[3], PWM_TRIGGER | self.duty1()),
        ])
    }
}

/// The no-op write proof: each register written with the value just read, then read back.
/// Returns a mask of the registers whose readback differs (bit n for `PWM[n]`), 0 when all held.
/// Refuses (None) a channel 1 duty above the cap before any write.
pub fn noop_writes(before: &Pwm, cap: u32) -> Option<[(u32, u32); 4]> {
    if before.duty1() > cap {
        return None;
    }
    Some([
        (PWM[0], before.0[0]),
        (PWM[1], before.0[1]),
        (PWM[2], before.0[2]),
        (PWM[3], before.0[3]),
    ])
}

/// Mask of the registers whose readback differs from what was written (trigger bit ignored).
pub fn noop_mismatch(written: &Pwm, read: &Pwm) -> u32 {
    let mut mask = 0;
    for index in 0..4 {
        if written.0[index] & DUTY_MASK != read.0[index] & DUTY_MASK {
            mask |= 1 << index;
        }
    }
    mask
}

/// Bytes of the version-1 ACR DMEM descriptor at the start of the ACR's data section: Nouveau
/// `struct flcn_acr_desc_v1` (include/nvfw/acr.h) and NVIDIA's only `RM_FLCN_ACR_DESC`
/// (open-gpu-kernel-modules rmlsfm.h): 0x200 reserved bytes, `signatures[4]` at 0x200,
/// wpr_region_id 0x210, wpr_offset 0x214, mmu_memory_range 0x218, no_regions 0x21c, two region
/// props of 7 words (with shadow_mem_start_addr) from 0x220, ucode_blob_size 0x258,
/// ucode_blob_base 0x260, vpr_desc 0x268..0x278. `gp107_acr::prepare_load` writes 0x210..0x23c.
pub const V1_DESCRIPTOR_BYTES: u32 = 0x278;

/// The 580 ACR descriptor gate. The descriptor sits at the data section's image offset
/// (Nouveau `nvkm_falcon_fw` sets `dmem_base_img` to the load header's `os_data_offset`; the
/// tagged layout record's word 2), and the HS signature is installed at the signature bundle's
/// patch location, an absolute image offset (master's `run_legacy_acr_hs_falcon` writes it at
/// `image[patch_loc]`). The patch location does not encode the descriptor version: it only
/// has to lie inside the data section and clear of the whole version-1 descriptor, which in
/// turn has to fit in the data section.
pub fn descriptor_clear_of_signature(signature_offset: usize, dmem: core::ops::Range<u32>) -> bool {
    let start = dmem.start as usize;
    let end = dmem.end as usize;
    let descriptor_end = start + V1_DESCRIPTOR_BYTES as usize;
    descriptor_end <= end
        && signature_offset >= descriptor_end
        && signature_offset
            .checked_add(16)
            .is_some_and(|sig_end| sig_end <= end)
}

/// How the first message looked.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Framing {
    /// Framebuffer queues: the INIT element at surface + 0x10200 (unit 0x0f, type 0), queue
    /// positions as element indices.
    Fbq(InitMessage),
    /// Nouveau gm20b style: queue positions are DMEM byte offsets and the message is in DMEM.
    Dmem { head: u32, tail: u32 },
    /// No message (head equals tail and the surface slot is empty).
    None,
    /// Something else: positions moved but neither form matches.
    Unknown { head: u32, tail: u32 },
}

impl Framing {
    /// Note value: 1 FBQ, 2 DMEM, 3 none, 4 unknown.
    pub const fn code(&self) -> u32 {
        match self {
            Self::Fbq(_) => 1,
            Self::Dmem { .. } => 2,
            Self::None => 3,
            Self::Unknown { .. } => 4,
        }
    }
}

/// Classify from the message queue positions (0x10a4c8 head, 0x10a4cc tail) and the first
/// 0x3c bytes of the surface's message queue.
pub fn classify(head: u32, tail: u32, slot: &[u8; pmu_fbq::INIT_MESSAGE_BYTES]) -> Framing {
    if head < pmu_fbq::ELEMENTS && tail < pmu_fbq::ELEMENTS {
        if let Some(message) = InitMessage::parse(slot) {
            return Framing::Fbq(message);
        }
        if head == tail && slot.iter().all(|byte| *byte == 0) {
            return Framing::None;
        }
        return Framing::Unknown { head, tail };
    }
    if head != tail && head & 3 == 0 && tail & 3 == 0 {
        return Framing::Dmem { head, tail };
    }
    Framing::Unknown { head, tail }
}

/// The argument block at the end of DMEM, in the 580 layout GV100 and GP107 use
/// (`pmu_ls_start::Arguments`): CPU clock in Hz, the surface's PMU virtual address and its
/// transfer index and size, flags (4 when fuse 0xc04 bit 0 is clear, as GP107 computes it).
pub fn arguments(
    cpu_khz: u32,
    surface_va: u64,
    surface_bytes: u32,
    fuse_c04: u32,
) -> [u8; ARGUMENT_BYTES] {
    Arguments {
        cpu_frequency_hz: cpu_khz.wrapping_mul(1000),
        surface_address: surface_va,
        surface_params: DMA_INDEX_VIRTUAL << 29 | surface_bytes,
        flags: if fuse_c04 & 1 == 0 { 4 } else { 0 },
        word_cb0: 0,
    }
    .to_bytes()
}

/// DMEM offset of the argument block: DMEM bytes from HWCFG minus the block.
pub const fn argument_offset(hwcfg: u32) -> u32 {
    super::pmu_ls_start::dmem_bytes(hwcfg).wrapping_sub(ARGUMENT_BYTES as u32)
}

/// The PMU's bootloader IMEM offset from a composed WPR image: the WPR header with falcon id 0
/// (24-byte entries, terminated by 0xffffffff) names its LSB header, whose word 4 after the
/// 192-byte signature is `bl_imem_off` (`lsf_entry::Entry::write_headers`).
pub fn pmu_boot_vector(image: &[u8]) -> Option<u32> {
    let word = |offset: usize| {
        image
            .get(offset..offset + 4)
            .map(|bytes| u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
    };
    for index in 0..8 {
        let id = word(index * 24)?;
        if id == u32::MAX {
            return None;
        }
        if id == 0 {
            let lsb = word(index * 24 + 4)? as usize;
            return word(lsb.checked_add(192 + 4 * 4)?);
        }
    }
    None
}

const PAGE: u64 = 0x1000;
const LEAF_SPAN: u64 = 0x20_0000;
/// Pages of the PMU instance block built by `instance_tables`: instance, root, three
/// directories, then one 4 KiB page table per 2 MiB of each mapping.
pub fn instance_pages(mappings: &[(u64, u64, u64)]) -> Option<usize> {
    let mut pages = 5usize;
    for &(va, _, bytes) in mappings {
        let offset = va % LEAF_SPAN;
        pages += usize::try_from((offset + bytes).div_ceil(LEAF_SPAN)).ok()?;
    }
    Some(pages)
}

/// The PMU instance block for several mappings `(virtual address, framebuffer address, bytes)`,
/// in the small-page layout of `gp107_firmware::instance_image` (page directory base at +0x200
/// with the volatile and big-page bits, VA limit at +0x208, root, three directories, then leaf
/// tables): one block that maps the ACR code at its VA and the RTOS surface at 0x4000000, so the
/// `instance_tables` refused its inputs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BadMapping;

/// PMU stays bound to the same instance across the ACR and the RTOS start. `image` must be zero.
/// [`BadMapping`] when a mapping is unaligned or overlaps another, or `image` has the wrong size.
pub fn instance_tables(
    instance: u64,
    mappings: &[(u64, u64, u64)],
    image: &mut [u8],
) -> Result<(), BadMapping> {
    let pages = instance_pages(mappings).ok_or(BadMapping)?;
    if instance & (PAGE - 1) != 0 || image.len() != pages * PAGE as usize {
        return Err(BadMapping);
    }
    let store = |image: &mut [u8], offset: usize, value: u64| {
        image[offset..offset + 8].copy_from_slice(&value.to_le_bytes());
    };
    let root = instance + PAGE;
    store(image, 0x200, root | (1 << 10) | (1 << 11));
    store(image, 0x208, (1u64 << 49) - 1);
    store(image, 0x210, 0);
    for page in 1..=3 {
        let next = instance + (page + 1) * PAGE;
        store(image, (page * PAGE) as usize, (next >> 4) | 2);
    }
    let mut leaf_page = 5u64;
    for &(va, data, bytes) in mappings {
        if (va | data) & (PAGE - 1) != 0 || bytes == 0 || va >= 0x2000_0000 {
            return Err(BadMapping);
        }
        let offset = va % LEAF_SPAN;
        let leaves = (offset + bytes).div_ceil(LEAF_SPAN);
        for leaf in 0..leaves {
            let index = (va / LEAF_SPAN + leaf) as usize;
            // The image starts zero: a set directory entry means two mappings share a leaf.
            let entry = (4 * PAGE) as usize + index * 16 + 8;
            if index >= 256 || image[entry..entry + 8].iter().any(|byte| *byte != 0) {
                return Err(BadMapping);
            }
            let next = instance + (leaf_page + leaf) * PAGE;
            store(image, (4 * PAGE) as usize + index * 16 + 8, (next >> 4) | 2);
        }
        for page in 0..bytes.div_ceil(PAGE) {
            let address = data + page * PAGE;
            let index = (offset / PAGE + page) as usize;
            store(
                image,
                (leaf_page * PAGE) as usize + index * 8,
                (address >> 4) | 1,
            );
        }
        leaf_page += leaves;
    }
    Ok(())
}

// Stage 2 (gp100_pmu_rtos=3) layout probe: copy-out list and surface scan bookkeeping.

/// Mode 3 copy-outs: (unit, class, scratch bytes), in the order of the stage 2 plan. Units and
/// scratch sizes are the ones the repo's GP107 580 PMU path uses for the same classes
/// (`kernel/gp107_pmu.rs`: VOLT 0x0e, CLK 0x0d, PERF 0x13, THERM 0x14).
pub const COPY_OUTS: [(u8, u8, usize); 13] = [
    (0x0e, 0x13, 0x40),
    (0x0e, 0x12, 0x50),
    (0x0e, 0x14, 0x20),
    (0x0d, 1, 0x190),
    (0x0d, 2, 0xb0),
    (0x0d, 3, 0x40),
    (0x0d, 4, 0x40),
    (0x0d, 5, 0x110),
    (0x0d, 6, 0xe0),
    (0x13, 0x19, 0x1e0),
    (0x13, 0x1a, 0x110),
    (0x14, 0x22, 0x20),
    (0x14, 0x23, 0x30),
];
/// One query of the stage 2 plan: an index into `COPY_OUTS`, or a VOLT rail voltage read.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Query {
    CopyOut(u8),
    Rail(u8),
}

/// Queries one plan can hold: the 13 copy-outs and the two rails.
pub const PLAN_MAX: usize = COPY_OUTS.len() + 2;

/// The plan of the `gp100_pmu_query` module parameter (mode 3):
/// - 0 (default): the 13 copy-outs in `COPY_OUTS` order, then rail 0, then rail 1;
/// - 1..=13: copy-out n alone (1 = VOLT 0x13 ... 13 = THERM 0x23);
/// - 14: rail 0 alone; 15: rail 1 alone;
/// - 16: stage 2's first order: rail 0, rail 1, then the 13 copy-outs.
///
/// Returns the number of queries, or `None` for any other value (no query is sent).
pub fn query_plan(select: u32, plan: &mut [Query; PLAN_MAX]) -> Option<usize> {
    let copy_outs = COPY_OUTS.len() as u32;
    let mut length = 0;
    let mut push = |query| {
        plan[length] = query;
        length += 1;
    };
    match select {
        0 => {
            (0..copy_outs as u8).for_each(|index| push(Query::CopyOut(index)));
            push(Query::Rail(0));
            push(Query::Rail(1));
        }
        n if n <= copy_outs => push(Query::CopyOut((n - 1) as u8)),
        14 => push(Query::Rail(0)),
        15 => push(Query::Rail(1)),
        16 => {
            push(Query::Rail(0));
            push(Query::Rail(1));
            (0..copy_outs as u8).for_each(|index| push(Query::CopyOut(index)));
        }
        _ => return None,
    }
    Some(length)
}

/// What the registers say after a request got no usable reply (`note::VERDICT`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Verdict {
    /// Running, the command was taken (queue tail reached the head), nothing left in the
    /// message queue: the request was consumed and no reply was posted.
    Ignored = 1,
    /// Running, but the command queue tail did not move: the request was never read.
    NotRead = 2,
    /// Running, command taken, a message still in the message queue: a reply or event the
    /// transport left there (rejected, or posted after the deadline).
    MessageLeft = 3,
    /// The falcon halted (CPUCTL halted bit or the halt interrupt).
    Halted = 4,
}

/// `cpuctl` and `irqstat` of the PMU, the low-priority command queue's head and tail, and the
/// message queue's head and tail, all read after the request.
pub fn verdict(cpuctl: u32, irqstat: u32, command: (u32, u32), message: (u32, u32)) -> Verdict {
    if cpuctl & 0x10 != 0 || irqstat & 0x10 != 0 {
        Verdict::Halted
    } else if command.0 != command.1 {
        Verdict::NotRead
    } else if message.0 != message.1 {
        Verdict::MessageLeft
    } else {
        Verdict::Ignored
    }
}

pub const PATTERN: u32 = 0xa5a5_a5a5;
/// The queues (HPQ from 0x200, LPQ, MSGQ) and the INIT area up to 0x10644, never touched.
pub const QUEUES_END: u32 = 0x1_0644;

/// Word ranges found by a scan: the first 8 kept, all counted.
#[derive(Default, Debug)]
pub struct Ranges {
    pub list: [(u32, u32); 8],
    pub count: u32,
    pub bytes: u32,
    /// End of the most recent range (kept or not).
    end: u32,
}

impl Ranges {
    /// Adds the word at `offset`; scans add in increasing order.
    pub fn add(&mut self, offset: u32) {
        self.bytes += 4;
        if self.count > 0 && self.end == offset {
            self.end += 4;
            if let Some(last) = self.list.get_mut(self.count as usize - 1) {
                last.1 += 4;
            }
            return;
        }
        if let Some(slot) = self.list.get_mut(self.count as usize) {
            *slot = (offset, 4);
        }
        self.count += 1;
        self.end = offset + 4;
    }

    pub fn stored(&self) -> &[(u32, u32)] {
        &self.list[..(self.count as usize).min(self.list.len())]
    }
}

/// The end of the skipped range `offset` lies in, if any.
pub fn skipped(offset: u32, skip: &Ranges) -> Option<u32> {
    if (super::pmu_fbq::HPQ_OFFSET..QUEUES_END).contains(&offset) {
        return Some(QUEUES_END);
    }
    skip.stored()
        .iter()
        .find(|(start, bytes)| (*start..start + bytes).contains(&offset))
        .map(|(start, bytes)| start + bytes)
}

#[cfg(test)]
mod tests {
    extern crate std;
    use super::*;
    use std::vec;

    const SNAP: Pwm = Pwm([0xa0, 0x50, 0xa0, 61]);

    #[test]
    fn caps_follow_the_pci_address_and_default_low() {
        assert_eq!(duty_cap(0, 0x0a, 0, 0), 62);
        assert_eq!(duty_cap(0, 0x09, 0, 0), 68);
        assert_eq!(duty_cap(0, 0x0b, 0, 0), 62);
        assert_eq!(duty_cap(1, 0x09, 0, 0), 62);
        assert_eq!(duty_cap(0, 0x09, 0, 1), 62);
    }

    #[test]
    fn watchdog_verdicts() {
        assert_eq!(SNAP.check(&SNAP, 62), Ok(()));
        assert_eq!(SNAP.check(&Pwm([0xa0, 0x50, 0xa0, 60]), 62), Ok(()));
        assert_eq!(
            SNAP.check(&Pwm([0xa0, 0x50, 0xa0, PWM_TRIGGER | 61]), 62),
            Ok(())
        );
        assert_eq!(
            SNAP.check(&Pwm([0x360, 0x50, 0xa0, 61]), 62),
            Err(Trip::Period(0))
        );
        assert_eq!(
            SNAP.check(&Pwm([0xa0, 0x50, 0x360, 61]), 62),
            Err(Trip::Period(2))
        );
        assert_eq!(
            SNAP.check(&Pwm([0xa0, 0x51, 0xa0, 61]), 62),
            Err(Trip::Channel0Duty)
        );
        assert_eq!(
            SNAP.check(&Pwm([0xa0, 0x50, 0xa0, 62]), 62),
            Err(Trip::DutyRose)
        );
        assert_eq!(
            SNAP.check(&Pwm([0xa0, 0x50, 0xa0, 63]), 62),
            Err(Trip::AboveCap)
        );
        assert_eq!(Trip::Period(2).code(), 3);
    }

    #[test]
    fn restore_writes_period_then_triggered_duty_and_respects_the_cap() {
        assert_eq!(
            SNAP.restore_writes(62),
            Some([
                (0x20340, 0xa0),
                (0x20344, 0x8000_0050),
                (0x20348, 0xa0),
                (0x2034c, 0x8000_003d),
            ])
        );
        assert_eq!(Pwm([0xa0, 0x50, 0xa0, 63]).restore_writes(62), None);
        assert_eq!(noop_writes(&Pwm([0xa0, 0x50, 0xa0, 63]), 62), None);
        assert_eq!(noop_writes(&SNAP, 62).unwrap()[3], (0x2034c, 61));
    }

    #[test]
    fn noop_mismatch_masks_changed_registers() {
        assert_eq!(noop_mismatch(&SNAP, &SNAP), 0);
        assert_eq!(noop_mismatch(&SNAP, &Pwm([0xa0, 0x50, 0xa1, 0])), 0b1100);
    }

    #[test]
    fn descriptor_gate_keeps_the_signature_clear_of_the_v1_descriptor() {
        // The first card run: patch location 0xf20 bytes into the data section.
        assert!(descriptor_clear_of_signature(0x1f20, 0x1000..0x2000));
        assert!(descriptor_clear_of_signature(0x1278, 0x1000..0x1288));
        // Inside the descriptor (the old 0x200 assumption) or before the data section.
        assert!(!descriptor_clear_of_signature(0x1200, 0x1000..0x2000));
        assert!(!descriptor_clear_of_signature(0x1277, 0x1000..0x2000));
        assert!(!descriptor_clear_of_signature(0x800, 0x1000..0x2000));
        // Past the data section, or a data section too small for the descriptor.
        assert!(!descriptor_clear_of_signature(0x1ff8, 0x1000..0x2000));
        assert!(!descriptor_clear_of_signature(0x1270, 0x1000..0x1270));
    }

    #[test]
    fn classifies_both_framings() {
        let mut slot = [0u8; pmu_fbq::INIT_MESSAGE_BYTES];
        assert_eq!(classify(0, 0, &slot), Framing::None);
        slot[0] = 0x0f;
        slot[0x22] = 0x40;
        slot[0x26] = 0;
        match classify(1, 0, &slot) {
            Framing::Fbq(message) => assert_eq!(message.memory_bytes, 0x40),
            other => panic!("{other:?}"),
        }
        let empty = [0u8; pmu_fbq::INIT_MESSAGE_BYTES];
        assert_eq!(
            classify(0x8a40, 0x8a00, &empty),
            Framing::Dmem {
                head: 0x8a40,
                tail: 0x8a00
            }
        );
        assert_eq!(
            classify(3, 0, &empty),
            Framing::Unknown { head: 3, tail: 0 }
        );
        assert_eq!(classify(0x8a00, 0x8a00, &empty).code(), 4);
    }

    #[test]
    fn boot_vector_comes_from_the_pmu_header() {
        let mut image = vec![0u8; 0x1000];
        let mut put = |offset: usize, value: u32| {
            image[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
        };
        put(0, 3);
        put(4, 0x200);
        put(24, 0);
        put(28, 0x300);
        put(48, u32::MAX);
        put(0x300 + 192 + 16, 0x5e00);
        assert_eq!(pmu_boot_vector(&image), Some(0x5e00));
        let mut none = vec![0u8; 0x100];
        none[..4].copy_from_slice(&u32::MAX.to_le_bytes());
        assert_eq!(pmu_boot_vector(&none), None);
    }

    #[test]
    fn arguments_follow_the_580_layout() {
        let bytes = arguments(108_000, 0x400_0000, 0x20_7a00, 0);
        assert_eq!(&bytes[..4], &108_000_000u32.to_le_bytes());
        assert_eq!(&bytes[0x1c..0x24], &0x400_0000u64.to_le_bytes());
        assert_eq!(&bytes[0x24..0x28], &(1u32 << 29 | 0x20_7a00).to_le_bytes());
        assert_eq!(&bytes[0x28..0x2c], &4u32.to_le_bytes());
        assert_eq!(arguments(1, 0, 0, 1)[0x28], 0);
        assert_eq!(argument_offset(0x400d_40c0), 0x9fd0);
    }

    #[test]
    fn one_instance_maps_code_and_surface() {
        let instance = 0x3_f000_0000;
        let maps = [
            (0x1_0000, 0x3_e000_0000, 0x1_0000),
            (0x400_0000, 0x3_f000_8000, 0x20_7a00),
        ];
        let pages = instance_pages(&maps).unwrap();
        assert_eq!(pages, 8);
        let mut image = vec![0u8; pages * 0x1000];
        instance_tables(instance, &maps, &mut image).unwrap();
        let word =
            |offset: usize| u64::from_le_bytes(image[offset..offset + 8].try_into().unwrap());
        assert_eq!(word(0x200), (instance + 0x1000) | 0xc00);
        // Leaf 0 -> page 5, leaves 32 and 33 -> pages 6 and 7.
        assert_eq!(word(0x4000 + 8), ((instance + 0x5000) >> 4) | 2);
        assert_eq!(word(0x4000 + 32 * 16 + 8), ((instance + 0x6000) >> 4) | 2);
        assert_eq!(word(0x4000 + 33 * 16 + 8), ((instance + 0x7000) >> 4) | 2);
        // Code page 0 at VA 0x10000 (index 16 of leaf 0).
        assert_eq!(word(0x5000 + 16 * 8), (0x3_e000_0000u64 >> 4) | 1);
        // Surface page 0 at index 0 of leaf 32; the last page in leaf 33.
        assert_eq!(word(0x6000), (0x3_f000_8000u64 >> 4) | 1);
        let last = 0x20_7a00u64.div_ceil(0x1000) - 1;
        assert_eq!(
            word(0x6000 + last as usize * 8),
            ((0x3_f000_8000 + last * 0x1000) >> 4) | 1
        );
        let mut overlap = vec![0u8; 0x7000];
        assert!(instance_tables(
            instance,
            &[(0x1_0000, 0, 0x1000), (0x2_0000, 0, 0x1000)],
            &mut overlap
        )
        .is_err());
    }

    #[test]
    fn ranges_merge_contiguous_words_and_count_past_the_list() {
        let mut ranges = Ranges::default();
        for offset in [0x100, 0x104, 0x108, 0x200, 0x300, 0x304] {
            ranges.add(offset);
        }
        assert_eq!(ranges.count, 3);
        assert_eq!(ranges.bytes, 24);
        assert_eq!(ranges.stored(), &[(0x100, 12), (0x200, 4), (0x300, 8)]);
        let mut many = Ranges::default();
        for index in 0..12u32 {
            many.add(index * 0x10);
            many.add(index * 0x10 + 4);
        }
        // Twelve two-word ranges: eight kept, all counted, contiguous words never miscounted.
        assert_eq!(many.count, 12);
        assert_eq!(many.bytes, 96);
        assert_eq!(many.stored().len(), 8);
        assert_eq!(many.stored()[7], (0x70, 8));
    }

    #[test]
    fn scans_skip_the_queues_init_area_and_given_ranges() {
        let mut skip = Ranges::default();
        skip.add(0x2_0000);
        skip.add(0x2_0004);
        assert_eq!(skipped(0x1fc, &skip), None);
        assert_eq!(skipped(0x200, &skip), Some(QUEUES_END));
        assert_eq!(skipped(0x1_0640, &skip), Some(QUEUES_END));
        assert_eq!(skipped(0x1_0644, &skip), None);
        assert_eq!(skipped(0x2_0004, &skip), Some(0x2_0008));
        assert_eq!(skipped(0x2_0008, &skip), None);
    }

    #[test]
    fn copy_outs_cover_the_stage_two_classes_with_room_in_command_memory() {
        let classes: std::vec::Vec<(u8, u8)> = COPY_OUTS
            .iter()
            .map(|&(unit, class, _)| (unit, class))
            .collect();
        assert_eq!(classes.len(), 13);
        assert_eq!(&classes[..3], &[(0x0e, 0x13), (0x0e, 0x12), (0x0e, 0x14)]);
        assert!(classes[3..9]
            .iter()
            .zip(1..=6)
            .all(|(&(u, c), n)| u == 0x0d && c == n));
        assert_eq!(
            &classes[9..],
            &[(0x13, 0x19), (0x13, 0x1a), (0x14, 0x22), (0x14, 0x23)]
        );
        // Request (0x14) plus scratch must fit a command element's heap (0x800, INIT 0x800).
        assert!(COPY_OUTS
            .iter()
            .all(|&(_, _, scratch)| (0x14 + scratch + 0x17) & !3 < 0x800));
    }

    #[test]
    fn query_plans_follow_the_parameter() {
        let mut plan = [Query::Rail(9); PLAN_MAX];
        assert_eq!(query_plan(0, &mut plan), Some(15));
        assert_eq!(plan[0], Query::CopyOut(0));
        assert_eq!(plan[12], Query::CopyOut(12));
        assert_eq!(&plan[13..], &[Query::Rail(0), Query::Rail(1)]);
        assert_eq!(query_plan(1, &mut plan), Some(1));
        assert_eq!(plan[0], Query::CopyOut(0));
        assert_eq!(query_plan(13, &mut plan), Some(1));
        assert_eq!(plan[0], Query::CopyOut(12));
        assert_eq!(query_plan(14, &mut plan), Some(1));
        assert_eq!(plan[0], Query::Rail(0));
        assert_eq!(query_plan(15, &mut plan), Some(1));
        assert_eq!(plan[0], Query::Rail(1));
        assert_eq!(query_plan(16, &mut plan), Some(15));
        assert_eq!(&plan[..2], &[Query::Rail(0), Query::Rail(1)]);
        assert_eq!(plan[14], Query::CopyOut(12));
        assert_eq!(query_plan(17, &mut plan), None);
    }

    #[test]
    fn verdicts_tell_a_halted_pmu_from_an_ignored_request() {
        assert_eq!(verdict(0x10, 0, (1, 1), (0, 0)), Verdict::Halted);
        assert_eq!(verdict(0x60, 0x10, (1, 1), (0, 0)), Verdict::Halted);
        assert_eq!(verdict(0x60, 0x40, (2, 1), (0, 0)), Verdict::NotRead);
        assert_eq!(verdict(0x60, 0x40, (2, 2), (3, 2)), Verdict::MessageLeft);
        assert_eq!(verdict(0x60, 0x40, (2, 2), (3, 3)), Verdict::Ignored);
    }
}
