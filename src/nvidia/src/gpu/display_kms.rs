//! Physical Display / KMS / DRM (`NVDisplay` + Maxwell/Pascal EVO + `0x402c` I2C/EDID + vblank IRQ).
//!
//! Provides hardware EDID 1.4 parsing over `NV40_I2C` (`0x402c`) DDC address `0x50`,
//! `NVDisplay` and Maxwell/Pascal EVO (`v02_01`–`v02_08`) head vblank interrupt
//! arming/acknowledgment, hardware LOADV counters, and display channel flip commit
//! helpers for physical monitor output on Maxwell–Blackwell.

#[path = "evo_planes.rs"]
pub mod evo_planes;

use crate::gpu::bar0_poll::is_pri_fault_word;
use crate::gpu::registers::RegisterIo;
use crate::gpu::stage::GPU_IS_LOST;
use crate::rmapi::status;
use nv_rs_abi::NvStatus;

/// Standard DDC2B I2C 7-bit address for monitor EDID EEPROM.
pub const DDC_EDID_I2C_ADDR: u8 = 0x50;
/// Standard EDID 1.4 base block length.
pub const EDID_BLOCK_BYTES: usize = 128;

/// `NVDisplay` head timing event status & enable registers (`head = 0..4`).
pub const NV_PDISP_FE_EVT_STAT_HEAD_TIMING_BASE: u32 = 0x0061_1800;
pub const NV_PDISP_FE_EVT_EN_HEAD_TIMING_BASE: u32 = 0x0061_1a00;
pub const HEAD_TIMING_LAST_DATA_BIT: u32 = 1 << 0; // vblank / end-of-active-scanout
pub const HEAD_TIMING_RG_LINE_A_BIT: u32 = 1 << 1;

/// Maxwell/Pascal EVO (`v02_01`–`v02_08`) display RM interrupt dispatch (`dev_disp.h`).
/// Bit `24 + head` (`head = 0..4`) indicates a pending head interrupt.
pub const NV_PDISP_EVO_DSI_RM_INTR_DISPATCH: u32 = 0x0061_0088;
pub const EVO_INTR_DISPATCH_HEAD_SHIFT: u32 = 24;

/// Maxwell/Pascal EVO per-head interrupt status (W1C) & enable registers (`head = 0..4`,
/// stride `0x800`), verified against `disp/v02_04/dev_disp.h` and `[O]` GP104 traces.
pub const NV_PDISP_EVO_DSI_RM_INTR_HEAD_BASE: u32 = 0x0061_00bc;
pub const NV_PDISP_EVO_DSI_RM_INTR_EN0_HEAD_BASE: u32 = 0x0061_00c0;
pub const EVO_HEAD_REG_STRIDE: u32 = 0x0800;
pub const EVO_INTR_HEAD_VBLANK_BIT: u32 = 1 << 0;
pub const EVO_INTR_HEAD_PMU_RG_LINE_BIT: u32 = 1 << 29;
pub const EVO_INTR_HEAD_RM_RG_LINE_BIT: u32 = 1 << 31;

/// Maxwell/Pascal EVO hardware LOADV (vblank frame) counter (`disp/v02_04/dev_disp.h`,
/// `0x0061_6118 + head * 0x800`).
pub const NV_PDISP_EVO_PIPE_IN_LOADV_COUNTER_BASE: u32 = 0x0061_6118;

/// `NVDisplay` Core channel pushbuffer PUT/GET registers (`_nv040100rm`: `0x0068_0000`).
pub const NV_PDISP_CORE_PUT: u32 = 0x0068_0000;
pub const NV_PDISP_CORE_GET: u32 = 0x0068_0004;
/// Legacy EVO (Maxwell/Pascal) Core channel pushbuffer PUT/GET (`_nv040098rm`: `0x0064_0000`).
pub const NV_PDISP_EVO_CORE_PUT: u32 = 0x0064_0000;
pub const NV_PDISP_EVO_CORE_GET: u32 = 0x0064_0004;

/// Decoded preferred display mode from a verified 128-byte EDID 1.4 block.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EdidMode {
    pub manufacturer_id: u16,
    pub product_code: u16,
    pub pixel_clock_khz: u32,
    pub hactive: u16,
    pub hblank: u16,
    pub vactive: u16,
    pub vblank: u16,
    pub refresh_hz: u16,
}

/// Verifies EDID 1.4 header (`00 ff ff ff ff ff ff 00`) and 8-bit checksum, then
/// decodes the first Detailed Timing Descriptor (DTD) at bytes `54..72`.
pub fn parse_edid_preferred_mode(edid: &[u8; EDID_BLOCK_BYTES]) -> Result<EdidMode, NvStatus> {
    const HEADER: [u8; 8] = [0x00, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0x00];
    if edid[0..8] != HEADER {
        return Err(NvStatus(0x25)); // NV_ERR_INVALID_DATA
    }
    let mut sum = 0u8;
    let mut i = 0usize;
    while i < EDID_BLOCK_BYTES {
        sum = sum.wrapping_add(edid[i]);
        i += 1;
    }
    if sum != 0 {
        return Err(NvStatus(0x25));
    }

    let manufacturer_id = u16::from_be_bytes([edid[8], edid[9]]);
    let product_code = u16::from_le_bytes([edid[10], edid[11]]);

    // Detailed Timing Descriptor #1 at offset 54.
    let pclk_10khz = u16::from_le_bytes([edid[54], edid[55]]) as u32;
    if pclk_10khz == 0 {
        return Err(NvStatus(0x25));
    }
    let pixel_clock_khz = pclk_10khz * 10;
    let hactive = (edid[56] as u16) | (((edid[58] as u16) & 0xf0) << 4);
    let hblank = (edid[57] as u16) | (((edid[58] as u16) & 0x0f) << 8);
    let vactive = (edid[59] as u16) | (((edid[61] as u16) & 0xf0) << 4);
    let vblank = (edid[60] as u16) | (((edid[61] as u16) & 0x0f) << 8);
    if hactive == 0 || vactive == 0 {
        return Err(NvStatus(0x25)); // NV_ERR_INVALID_DATA
    }

    let htotal = u64::from(hactive) + u64::from(hblank);
    let vtotal = u64::from(vactive) + u64::from(vblank);
    let pixels_per_frame = htotal.saturating_mul(vtotal);
    if pixels_per_frame == 0 {
        return Err(NvStatus(0x25)); // NV_ERR_INVALID_DATA
    }
    let refresh_hz = (u64::from(pixel_clock_khz)
        .saturating_mul(1000)
        .saturating_add(pixels_per_frame / 2)
        / pixels_per_frame)
        .min(u64::from(u16::MAX)) as u16;

    Ok(EdidMode {
        manufacturer_id,
        product_code,
        pixel_clock_khz,
        hactive,
        hblank,
        vactive,
        vblank,
        refresh_hz,
    })
}

/// Arms or disarms hardware vblank interrupts for `NVDisplay` `head` (`0..4`).
pub fn set_head_vblank_irq(
    io: &mut impl RegisterIo,
    head: u8,
    enable: bool,
) -> Result<(), NvStatus> {
    if head >= 4 {
        return Err(NvStatus(0x1f));
    }
    let reg = NV_PDISP_FE_EVT_EN_HEAD_TIMING_BASE + (head as u32) * 4;
    let cur = io.read32(reg)?;
    if cur == u32::MAX {
        return Err(NvStatus(0x0f)); // NV_ERR_GPU_IS_LOST
    }
    let next = if enable {
        cur | HEAD_TIMING_LAST_DATA_BIT
    } else {
        cur & !HEAD_TIMING_LAST_DATA_BIT
    };
    io.write32(reg, next)
}

/// Services and clears pending `NVDisplay` vblank interrupts across all 4 heads.
/// Returns a bitmask of heads that fired vblank.
pub fn service_vblank_irqs(io: &mut impl RegisterIo) -> Result<u8, NvStatus> {
    let mut fired = 0u8;
    for head in 0u8..4 {
        let stat_reg = NV_PDISP_FE_EVT_STAT_HEAD_TIMING_BASE + (head as u32) * 4;
        let stat = io.read32(stat_reg)?;
        if stat == u32::MAX {
            return Err(NvStatus(0x0f)); // NV_ERR_GPU_IS_LOST
        }
        if (stat & HEAD_TIMING_LAST_DATA_BIT) != 0 {
            io.write32(stat_reg, HEAD_TIMING_LAST_DATA_BIT)?;
            fired |= 1u8 << head;
        }
    }
    Ok(fired)
}

/// Submits a Core display channel flip by advancing `NV_PDISP_CORE_PUT`.
pub fn commit_core_flip(io: &mut impl RegisterIo, new_put: u32) -> Result<(), NvStatus> {
    if (new_put & 3) != 0 {
        return Err(NvStatus(0x1f));
    }
    io.write32(NV_PDISP_CORE_PUT, new_put)
}

/// Arms or disarms hardware vblank interrupts on Maxwell/Pascal EVO (`v02_01`–`v02_08`)
/// for `head` (`0..4`), clearing any stale pending `VBLANK` bit in `NV_PDISP_DSI_RM_INTR_HEAD`
/// (`0x6100bc + head * 0x800`) before updating `NV_PDISP_DSI_RM_INTR_EN0_HEAD`
/// (`0x6100c0 + head * 0x800`) while preserving non-vblank enable bits.
pub fn set_evo_head_vblank_irq(
    io: &mut impl RegisterIo,
    head: u8,
    enable: bool,
) -> Result<(), NvStatus> {
    if head >= 4 {
        return Err(status::INVALID_ARGUMENT);
    }
    let stride = (head as u32) * EVO_HEAD_REG_STRIDE;
    let stat_reg = NV_PDISP_EVO_DSI_RM_INTR_HEAD_BASE + stride;
    let en_reg = NV_PDISP_EVO_DSI_RM_INTR_EN0_HEAD_BASE + stride;
    let cur = io.read32(en_reg)?;
    if is_pri_fault_word(cur) {
        return Err(GPU_IS_LOST);
    }
    io.write32(stat_reg, EVO_INTR_HEAD_VBLANK_BIT)?;
    let next = if enable {
        cur | EVO_INTR_HEAD_VBLANK_BIT
    } else {
        cur & !EVO_INTR_HEAD_VBLANK_BIT
    };
    io.write32(en_reg, next)
}

/// Error returned by [`service_evo_vblank_irqs`], preserving any heads whose `VBLANK`
/// interrupt bit was already W1C-acknowledged before the hardware I/O error occurred.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EvoVblankError {
    /// Bitmask of heads (`0..4`) already W1C-cleared prior to `status`.
    pub acknowledged_heads: u8,
    /// Underlying RM/hardware error (`GPU_IS_LOST`, bus fault, etc.).
    pub status: NvStatus,
}

/// Services and W1C-clears pending Maxwell/Pascal EVO vblank interrupts across heads `0..4`,
/// checking `NV_PDISP_DSI_RM_INTR_DISPATCH` (`0x610088`) bits `24..=27` before reading each
/// pending head's `NV_PDISP_DSI_RM_INTR_HEAD(head)` (`0x6100bc + head * 0x800`) and clearing
/// only bit 0 (`VBLANK`).
///
/// Reads all pending head status registers before issuing any W1C clears so a read/PRI fault on
/// a later head cannot silently lose an earlier head's interrupt; if a W1C write fails mid-pass,
/// [`EvoVblankError::acknowledged_heads`] reports every head already cleared.
pub fn service_evo_vblank_irqs(io: &mut impl RegisterIo) -> Result<u8, EvoVblankError> {
    let dispatch = io
        .read32(NV_PDISP_EVO_DSI_RM_INTR_DISPATCH)
        .map_err(|st| EvoVblankError {
            acknowledged_heads: 0,
            status: st,
        })?;
    if is_pri_fault_word(dispatch) {
        return Err(EvoVblankError {
            acknowledged_heads: 0,
            status: GPU_IS_LOST,
        });
    }
    let mut pending = 0u8;
    for head in 0u8..4 {
        if (dispatch & (1u32 << (EVO_INTR_DISPATCH_HEAD_SHIFT + u32::from(head)))) == 0 {
            continue;
        }
        let stat_reg = NV_PDISP_EVO_DSI_RM_INTR_HEAD_BASE + u32::from(head) * EVO_HEAD_REG_STRIDE;
        let stat = io.read32(stat_reg).map_err(|st| EvoVblankError {
            acknowledged_heads: 0,
            status: st,
        })?;
        if is_pri_fault_word(stat) {
            return Err(EvoVblankError {
                acknowledged_heads: 0,
                status: GPU_IS_LOST,
            });
        }
        if (stat & EVO_INTR_HEAD_VBLANK_BIT) != 0 {
            pending |= 1u8 << head;
        }
    }
    let mut acknowledged = 0u8;
    for head in 0u8..4 {
        if (pending & (1u8 << head)) == 0 {
            continue;
        }
        let stat_reg = NV_PDISP_EVO_DSI_RM_INTR_HEAD_BASE + u32::from(head) * EVO_HEAD_REG_STRIDE;
        io.write32(stat_reg, EVO_INTR_HEAD_VBLANK_BIT)
            .map_err(|st| EvoVblankError {
                acknowledged_heads: acknowledged,
                status: st,
            })?;
        acknowledged |= 1u8 << head;
    }
    Ok(acknowledged)
}

/// Reads the 32-bit Maxwell/Pascal EVO hardware LOADV (vblank frame) counter
/// `NV_PDISP_PIPE_IN_LOADV_COUNTER(head)` (`0x616118 + head * 0x800`, `disp/v02_04/dev_disp.h`).
pub fn read_evo_loadv_counter(io: &mut impl RegisterIo, head: u8) -> Result<u32, NvStatus> {
    if head >= 4 {
        return Err(status::INVALID_ARGUMENT);
    }
    io.read32(NV_PDISP_EVO_PIPE_IN_LOADV_COUNTER_BASE + u32::from(head) * EVO_HEAD_REG_STRIDE)
}

#[cfg(test)]
mod tests {
    extern crate std;
    use super::*;

    struct MockDispRegs {
        stat: [u32; 4],
        en: [u32; 4],
        put: u32,
    }

    impl RegisterIo for MockDispRegs {
        fn read32(&mut self, offset: u32) -> Result<u32, NvStatus> {
            for h in 0..4usize {
                if offset == NV_PDISP_FE_EVT_STAT_HEAD_TIMING_BASE + (h as u32) * 4 {
                    return Ok(self.stat[h]);
                }
                if offset == NV_PDISP_FE_EVT_EN_HEAD_TIMING_BASE + (h as u32) * 4 {
                    return Ok(self.en[h]);
                }
            }
            Ok(0)
        }
        fn write32(&mut self, offset: u32, value: u32) -> Result<(), NvStatus> {
            for h in 0..4usize {
                if offset == NV_PDISP_FE_EVT_STAT_HEAD_TIMING_BASE + (h as u32) * 4 {
                    self.stat[h] &= !value;
                    return Ok(());
                }
                if offset == NV_PDISP_FE_EVT_EN_HEAD_TIMING_BASE + (h as u32) * 4 {
                    self.en[h] = value;
                    return Ok(());
                }
            }
            if offset == NV_PDISP_CORE_PUT {
                self.put = value;
            }
            Ok(())
        }
    }

    #[test]
    fn parses_1080p60_edid_and_services_vblank_irqs() {
        // Construct a valid 1920x1080@60Hz (148.5 MHz, hblank=280, vblank=45) EDID 1.4 block.
        let mut edid = [0u8; EDID_BLOCK_BYTES];
        edid[0..8].copy_from_slice(&[0x00, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0x00]);
        edid[54..56].copy_from_slice(&14850u16.to_le_bytes()); // 148.50 MHz
        edid[56] = (1920 & 0xff) as u8;
        edid[57] = (280 & 0xff) as u8;
        edid[58] = (((1920 >> 8) as u8) << 4) | ((280 >> 8) as u8);
        edid[59] = (1080 & 0xff) as u8;
        edid[60] = (45 & 0xff) as u8;
        edid[61] = (((1080 >> 8) as u8) << 4) | ((45 >> 8) as u8);
        let sum: u8 = edid[..127].iter().fold(0u8, |a, &b| a.wrapping_add(b));
        edid[127] = 0u8.wrapping_sub(sum);

        let mode = parse_edid_preferred_mode(&edid).unwrap();
        assert_eq!(mode.hactive, 1920);
        assert_eq!(mode.vactive, 1080);
        assert_eq!(mode.refresh_hz, 60);

        let mut regs = MockDispRegs {
            stat: [HEAD_TIMING_LAST_DATA_BIT, 0, HEAD_TIMING_LAST_DATA_BIT, 0],
            en: [0; 4],
            put: 0,
        };
        set_head_vblank_irq(&mut regs, 0, true).unwrap();
        assert_eq!(regs.en[0], HEAD_TIMING_LAST_DATA_BIT);
        let fired = service_vblank_irqs(&mut regs).unwrap();
        assert_eq!(fired, 0b0101);
        assert_eq!(regs.stat[0], 0);
        commit_core_flip(&mut regs, 0x40).unwrap();
        assert_eq!(regs.put, 0x40);
        assert_eq!(NV_PDISP_CORE_PUT, 0x0068_0000);
        assert_eq!(NV_PDISP_EVO_CORE_PUT, 0x0064_0000);
    }

    #[test]
    fn edid_rejects_zero_active_timing_and_vblank_detects_lost_gpu() {
        let mut edid = [0u8; EDID_BLOCK_BYTES];
        edid[0..8].copy_from_slice(&[0x00, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0x00]);
        edid[54..56].copy_from_slice(&14850u16.to_le_bytes()); // non-zero pclk, 0x0 active
        let sum: u8 = edid[..127].iter().fold(0u8, |a, &b| a.wrapping_add(b));
        edid[127] = 0u8.wrapping_sub(sum);
        assert_eq!(parse_edid_preferred_mode(&edid), Err(NvStatus(0x25)));

        let mut lost = MockDispRegs {
            stat: [u32::MAX; 4],
            en: [u32::MAX; 4],
            put: 0,
        };
        assert_eq!(service_vblank_irqs(&mut lost), Err(NvStatus(0x0f)));
        assert_eq!(set_head_vblank_irq(&mut lost, 0, true), Err(NvStatus(0x0f)));
    }

    struct MockEvoVblank {
        dispatch: u32,
        head_stat: [u32; 4],
        head_en: [u32; 4],
        loadv: [u32; 4],
        fail_write_reg: Option<u32>,
        writes: std::vec::Vec<(u32, u32)>,
    }

    impl RegisterIo for MockEvoVblank {
        fn read32(&mut self, offset: u32) -> Result<u32, NvStatus> {
            if offset == NV_PDISP_EVO_DSI_RM_INTR_DISPATCH {
                return Ok(self.dispatch);
            }
            for h in 0..4usize {
                let s = (h as u32) * EVO_HEAD_REG_STRIDE;
                if offset == NV_PDISP_EVO_DSI_RM_INTR_HEAD_BASE + s {
                    return Ok(self.head_stat[h]);
                }
                if offset == NV_PDISP_EVO_DSI_RM_INTR_EN0_HEAD_BASE + s {
                    return Ok(self.head_en[h]);
                }
                if offset == NV_PDISP_EVO_PIPE_IN_LOADV_COUNTER_BASE + s {
                    return Ok(self.loadv[h]);
                }
            }
            Ok(0)
        }
        fn write32(&mut self, offset: u32, value: u32) -> Result<(), NvStatus> {
            if self.fail_write_reg == Some(offset) {
                return Err(GPU_IS_LOST);
            }
            self.writes.push((offset, value));
            for h in 0..4usize {
                let s = (h as u32) * EVO_HEAD_REG_STRIDE;
                if offset == NV_PDISP_EVO_DSI_RM_INTR_HEAD_BASE + s {
                    self.head_stat[h] &= !value;
                    return Ok(());
                }
                if offset == NV_PDISP_EVO_DSI_RM_INTR_EN0_HEAD_BASE + s {
                    self.head_en[h] = value;
                    return Ok(());
                }
            }
            Ok(())
        }
    }

    #[test]
    fn evo_head_vblank_irq_and_loadv_replay_gp104_head3() {
        // [O] GP104 Head 3: INTR_HEAD(3) = 0x6118bc (0x0200_0003), EN0_HEAD(3) = 0x6118c0 (0x40),
        // DISPATCH = 0x610088 (bit 27 = HEAD(3)), PIPE_IN_LOADV_COUNTER(3) = 0x617918.
        let mut evo = MockEvoVblank {
            dispatch: 0x0800_0100, // HEAD(3) | AWAKEN
            head_stat: [0, 0, 0, 0x0200_0003],
            head_en: [0x40; 4],
            loadv: [0, 0, 0, 42_000],
            fail_write_reg: None,
            writes: std::vec::Vec::new(),
        };
        assert_eq!(service_evo_vblank_irqs(&mut evo), Ok(1 << 3));
        // Only VBLANK bit 0 was W1C-cleared; bit 1 & bit 25 stay intact.
        assert_eq!(evo.head_stat[3], 0x0200_0002);
        assert_eq!(evo.writes, std::vec![(0x61_18bc, EVO_INTR_HEAD_VBLANK_BIT)]);

        // Multi-head read fault on Head 3 leaves Head 0 un-cleared (zero W1C writes).
        evo.writes.clear();
        evo.dispatch = (1 << 24) | (1 << 27);
        evo.head_stat = [EVO_INTR_HEAD_VBLANK_BIT, 0, 0, 0xbadf_0000];
        assert_eq!(
            service_evo_vblank_irqs(&mut evo),
            Err(EvoVblankError {
                acknowledged_heads: 0,
                status: GPU_IS_LOST,
            })
        );
        assert_eq!(evo.head_stat[0], EVO_INTR_HEAD_VBLANK_BIT);
        assert!(evo.writes.is_empty());

        // Mid-pass W1C write fault on Head 3 preserves Head 0 in acknowledged_heads.
        evo.head_stat = [EVO_INTR_HEAD_VBLANK_BIT, 0, 0, EVO_INTR_HEAD_VBLANK_BIT];
        evo.fail_write_reg = Some(0x61_18bc);
        assert_eq!(
            service_evo_vblank_irqs(&mut evo),
            Err(EvoVblankError {
                acknowledged_heads: 1 << 0,
                status: GPU_IS_LOST,
            })
        );
        assert_eq!(evo.head_stat[0], 0);
        assert_eq!(evo.head_stat[3], EVO_INTR_HEAD_VBLANK_BIT);
        evo.fail_write_reg = None;

        // Arm & disarm preserves existing EN0 bit 6 (0x40) and clears stale VBLANK first.
        evo.writes.clear();
        set_evo_head_vblank_irq(&mut evo, 3, true).unwrap();
        assert_eq!(evo.head_en[3], 0x41);
        set_evo_head_vblank_irq(&mut evo, 3, false).unwrap();
        assert_eq!(evo.head_en[3], 0x40);
        assert_eq!(
            evo.writes,
            std::vec![
                (0x61_18bc, 1),
                (0x61_18c0, 0x41),
                (0x61_18bc, 1),
                (0x61_18c0, 0x40),
            ]
        );
        assert_eq!(read_evo_loadv_counter(&mut evo, 3), Ok(42_000));

        // Guard rails: head >= 4 and PRI fault words.
        assert_eq!(
            set_evo_head_vblank_irq(&mut evo, 4, true),
            Err(status::INVALID_ARGUMENT)
        );
        assert_eq!(
            read_evo_loadv_counter(&mut evo, 4),
            Err(status::INVALID_ARGUMENT)
        );
        evo.dispatch = 0xbadf_0000;
        assert_eq!(
            service_evo_vblank_irqs(&mut evo),
            Err(EvoVblankError {
                acknowledged_heads: 0,
                status: GPU_IS_LOST,
            })
        );
        evo.head_en[0] = u32::MAX;
        assert_eq!(set_evo_head_vblank_irq(&mut evo, 0, true), Err(GPU_IS_LOST));
    }
}
