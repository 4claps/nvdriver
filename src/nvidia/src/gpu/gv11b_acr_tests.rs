extern crate std;

use super::*;
use std::collections::BTreeMap;
use std::vec;
use std::vec::Vec;

const ACR_FILE_BYTES: usize = 24832;
const DATA_OFFSET: usize = 0x200;
const OS_DATA: usize = 0x2c00;
const TEST_ERR_TIMEOUT: NvStatus = NvStatus(0x65);
const TEST_ERR_GENERIC: NvStatus = NvStatus(0xffff);

fn put(buf: &mut [u8], off: usize, value: u32) {
    buf[off..off + 4].copy_from_slice(&value.to_le_bytes());
}

fn get(buf: &[u8], off: usize) -> u32 {
    read_u32_le(buf, off).unwrap()
}

fn get64(buf: &[u8], off: usize) -> u64 {
    u64::from_le_bytes(buf[off..off + 8].try_into().unwrap())
}

fn put_words(buf: &mut [u8], off: usize, words: &[u32]) {
    for (i, w) in words.iter().enumerate() {
        put(buf, off + i * 4, *w);
    }
}

/// Header values parsed from the L4T `acr_ucode_prod.bin` (analysis doc §3).
fn acr_file() -> Vec<u8> {
    let mut f = vec![0u8; ACR_FILE_BYTES];
    put_words(&mut f, 0, &[0x10de, 1, 0x6100, 0x100, 0x200, 0x5f00]);
    put_words(
        &mut f,
        0x100,
        &[0x120, 0x10, 0x130, 0x10, 0x140, 0x144, 0x148, 0x24],
    );
    put(&mut f, 0x140, 0x3d00);
    put(&mut f, 0x144, 0);
    put_words(
        &mut f,
        0x148,
        &[0, 0x100, 0x2c00, 0x1200, 1, 0x100, 0x2b00, 0x100, 0],
    );
    for (i, b) in f[DATA_OFFSET..].iter_mut().enumerate() {
        *b = (i as u8) | 1;
    }
    put_words(
        &mut f,
        0x120,
        &[0xdddd_0000, 0xdddd_0001, 0xdddd_0002, 0xdddd_0003],
    );
    put_words(
        &mut f,
        0x130,
        &[0x1111_0000, 0x1111_0001, 0x1111_0002, 0x1111_0003],
    );
    f
}

#[derive(Default)]
struct Mock {
    regs: BTreeMap<u32, u32>,
    reads: Vec<u32>,
    writes: Vec<(u32, u32)>,
    halt: bool,
    scrub_stuck: bool,
    mailbox0_after: u32,
    bar0_error: u32,
    wpr_stale_reads: u32,
    fail_write: Option<(u32, NvStatus)>,
    fail_read_on: Option<(u32, NvStatus)>,
    fail_engine_readback: bool,
    drop_engine_reset_bit: bool,
    engine_readback_override: Option<u32>,
    cpuctl_after_start_override: Option<u32>,
    pmu_engine_fault_at: Option<(usize, u32)>,
    mailbox1_after_start_override: Option<u32>,
}

impl Mock {
    fn pmu(mailbox0_after: u32) -> Self {
        let mut m = Mock {
            halt: true,
            mailbox0_after,
            ..Default::default()
        };
        // 0x100 IMEM blocks (64 KiB), 0x40 DMEM blocks (16 KiB).
        m.regs.insert(PMU_HWCFG, 0x100 | (0x40 << 9));
        m
    }

    fn writes_to(&self, reg: u32) -> Vec<u32> {
        self.writes
            .iter()
            .filter(|(r, _)| *r == reg)
            .map(|(_, v)| *v)
            .collect()
    }

    fn index_of(&self, reg: u32, value: u32) -> usize {
        self.writes.iter().position(|w| *w == (reg, value)).unwrap()
    }
}

impl RegisterIo for Mock {
    fn read32(&mut self, offset: u32) -> Result<u32, NvStatus> {
        self.reads.push(offset);
        if let Some((r, st)) = self.fail_read_on {
            if r == offset {
                return Err(st);
            }
        }
        if offset == PMU_ENGINE {
            let idx = self.reads.iter().filter(|&&r| r == PMU_ENGINE).count() - 1;
            if let Some((fault_idx, val)) = self.pmu_engine_fault_at {
                if idx == fault_idx {
                    return Ok(val);
                }
            }
        }
        let stored = self.regs.get(&offset).copied().unwrap_or(0);
        if offset == PMU_ENGINE
            && stored & ENGINE_RESET != 0
            && self.writes.iter().any(|&(r, _)| r == PMU_DMACTL)
        {
            if self.fail_engine_readback {
                return Err(TEST_ERR_TIMEOUT);
            }
            if self.drop_engine_reset_bit {
                return Ok(stored & !ENGINE_RESET);
            }
            if let Some(val) = self.engine_readback_override {
                return Ok(val);
            }
        }
        Ok(match offset {
            PMU_DMACTL if self.scrub_stuck => DMACTL_SCRUBBING,
            PMU_CPUCTL
                if self.cpuctl_after_start_override.is_some()
                    && self
                        .writes
                        .iter()
                        .any(|&(r, v)| r == PMU_CPUCTL && (v & CPUCTL_STARTCPU) != 0) =>
            {
                self.cpuctl_after_start_override.unwrap()
            }
            PMU_CPUCTL if self.halt => CPUCTL_HALTED,
            PMU_MAILBOX0 => self.mailbox0_after,
            PMU_MAILBOX1
                if self.mailbox1_after_start_override.is_some()
                    && self
                        .writes
                        .iter()
                        .any(|&(r, v)| r == PMU_CPUCTL && (v & CPUCTL_STARTCPU) != 0) =>
            {
                self.mailbox1_after_start_override.unwrap()
            }
            PMU_BAR0_ERROR_STATUS => self.bar0_error,
            FB_MMU_WPR_INFO => {
                if self.wpr_stale_reads > 0 {
                    self.wpr_stale_reads -= 1;
                    return Ok(0);
                }
                let idx = stored & 0xf;
                self.regs.get(&(0xdead_0000 | idx)).copied().unwrap_or(0)
            }
            _ => stored,
        })
    }

    fn write32(&mut self, offset: u32, value: u32) -> Result<(), NvStatus> {
        if let Some((r, st)) = self.fail_write {
            if r == offset {
                return Err(st);
            }
        }
        self.writes.push((offset, value));
        if offset == PMU_BAR0_ERROR_STATUS {
            self.bar0_error &= !value;
        }
        self.regs.insert(offset, value);
        Ok(())
    }
}

#[test]
fn gv11b_security_state_selects_image() {
    let mut m = Mock::default();
    m.regs.insert(FUSE_OPT_PRIV_SEC_EN, 1);
    let s = read_security_state(&mut m).unwrap();
    assert!(s.needs_acr());
    assert!(!s.sec_debug_en);
    assert_eq!(s.image(), AcrImage::Prod);

    m.regs.insert(FUSE_OPT_SEC_DEBUG_EN, 1);
    m.regs.insert(PWR_PMU_SCPCTL_STAT, 1 << 20);
    let s = read_security_state(&mut m).unwrap();
    assert!(s.sec_debug_en);
    assert_eq!(s.image(), AcrImage::Dbg);

    m.regs.insert(FUSE_OPT_PRIV_SEC_EN, 0);
    m.regs.insert(PWR_PMU_SCPCTL_STAT, !(1 << 20));
    let s = read_security_state(&mut m).unwrap();
    assert!(!s.needs_acr());
    assert_eq!(s.image(), AcrImage::Prod);

    for bad in [u32::MAX, 0xbad0_0000, 0xbadf_0001] {
        for reg in [
            FUSE_OPT_PRIV_SEC_EN,
            FUSE_OPT_SEC_DEBUG_EN,
            PWR_PMU_SCPCTL_STAT,
        ] {
            let mut m = Mock::default();
            m.regs.insert(reg, bad);
            assert_eq!(read_security_state(&mut m), Err(Error::Io(GENERIC)));
        }
    }
}

fn wpr_mock(lo: u32, hi: u32) -> Mock {
    let mut m = Mock::default();
    m.regs.insert(0xdead_0002, lo);
    m.regs.insert(0xdead_0003, hi);
    m
}

#[test]
fn gv11b_wpr1_bounds_decode_and_validate() {
    let mut m = wpr_mock(0x0200_0002, 0x0203_fe03);
    let wpr = read_wpr1_bounds(&mut m).unwrap();
    assert_eq!(m.writes_to(FB_MMU_WPR_INFO), [2, 3]);
    assert_eq!(wpr.start, 0x2_0000_0000);
    assert_eq!(wpr.end, 0x2_03fe_0000 + 0x2_0000);
    assert_eq!(wpr.size(), 0x400_0000);

    // Non-128-KiB-aligned WPR1 start or end (4 KiB-aligned only) must fail.
    let mut m = wpr_mock(0x0200_0012, 0x0203_fe03);
    assert_eq!(read_wpr1_bounds(&mut m), Err(Error::InvalidWpr));
    let mut m = wpr_mock(0x0200_0002, 0x0203_ff13);
    assert_eq!(read_wpr1_bounds(&mut m), Err(Error::InvalidWpr));

    // Stale WPR_INFO index echo retries and succeeds once matching index arrives.
    let mut m = wpr_mock(0x0200_0002, 0x0203_fe03);
    m.wpr_stale_reads = 2;
    let wpr = read_wpr1_bounds(&mut m).unwrap();
    assert_eq!(m.writes_to(FB_MMU_WPR_INFO), [2, 2, 2, 3]);
    assert_eq!(wpr.start, 0x2_0000_0000);

    // Persistent stale index exhausts retry bound and fails.
    m.regs.insert(0xdead_0002, 0x0200_0000);
    assert_eq!(read_wpr1_bounds(&mut m), Err(Error::InvalidWpr));

    let mut m = wpr_mock(0x0300_0002, 0x0200_0003);
    assert_eq!(read_wpr1_bounds(&mut m), Err(Error::InvalidWpr));

    let mut m = wpr_mock(0x0000_0002, 0x0000_0003);
    assert_eq!(read_wpr1_bounds(&mut m), Err(Error::InvalidWpr));

    let mut m = wpr_mock(0x0100_0002, 0xffff_ff03);
    assert_eq!(read_wpr1_bounds(&mut m), Err(Error::DmaOutOfRange));

    let mut m = wpr_mock(0x00c9_8002, 0xbad0_0003);
    assert_eq!(read_wpr1_bounds(&mut m), Err(Error::Io(GENERIC)));
    let mut m = wpr_mock(0xffff_ffff, 0x0203_fe03);
    assert_eq!(read_wpr1_bounds(&mut m), Err(Error::Io(GENERIC)));
}

#[test]
fn gv11b_hs_acr_image_parses_l4t_layout() {
    let f = acr_file();
    let img = parse_hs_acr_image(&f).unwrap();
    assert_eq!(img.non_sec_code_off, 0);
    assert_eq!(img.non_sec_code_size, 0x100);
    assert_eq!(img.app_code_off, 0x100);
    assert_eq!(img.app_code_size, 0x2b00);
    assert_eq!(img.data_off, 0x2c00);
    assert_eq!(img.data_size, 0x1200);
    assert_eq!(img.sig_dbg_off, 0x120);
    assert_eq!(img.sig_prod_off, 0x130);
    assert_eq!(img.sig_patch_loc, 0x3d00);
    assert_eq!(img.sig_size, 0x10);
    assert_eq!(img.desc_file_offset(), DATA_OFFSET + OS_DATA);
    assert_eq!(img.payload(&f).unwrap().len(), 0x5f00);
}

fn rejects(mutate: impl Fn(&mut Vec<u8>), want: Error) {
    let mut f = acr_file();
    mutate(&mut f);
    assert_eq!(parse_hs_acr_image(&f), Err(want));
}

#[test]
fn gv11b_hs_acr_image_rejects_malformed() {
    rejects(
        |f| put(f, 0, 0x1234),
        Error::Fw(gv11b_fw::Error::InvalidMagic),
    );
    rejects(|f| put(f, 0x148 + 0x10, 2), Error::InvalidBounds);
    rejects(|f| put(f, 0x11c, 0x20), Error::InvalidBounds);
    // Oversized declared load_size past bin_size.
    rejects(|f| put(f, 0x11c, 0x6000), Error::InvalidBounds);
    // patch_loc pointer leaves the file.
    rejects(|f| put(f, 0x110, 0x7000), Error::Truncated);
    // Signature patch outside DMEM image.
    rejects(|f| put(f, 0x140, 0x2b00), Error::InvalidBounds);
    rejects(|f| put(f, 0x140, 0x3df8), Error::InvalidBounds);
    // Signature source past bin_size.
    rejects(|f| put(f, 0x144, 0x6000), Error::InvalidBounds);
    rejects(|f| put(f, 0x10c, 0x20), Error::InvalidBounds);
    // DMEM too small for flcn_acr_desc_v1.
    rejects(
        |f| {
            put(f, 0x148 + 0x0c, 0x200);
            put(f, 0x140, 0x2c00);
        },
        Error::InvalidBounds,
    );
    // DMEM past payload.
    rejects(|f| put(f, 0x148 + 0x0c, 0x3400), Error::InvalidBounds);
    // Secure code not 256-aligned (tag) / not word sized.
    rejects(|f| put(f, 0x148 + 0x14, 0x104), Error::InvalidBounds);
    rejects(|f| put(f, 0x148 + 0x18, 0x2afe), Error::InvalidBounds);
    // Offset overflow.
    rejects(|f| put(f, 0x148 + 0x14, 0xffff_ff00), Error::InvalidBounds);
    // Empty declared HS header (`header_offset == data_offset`) must be rejected.
    rejects(|f| put(f, 0x0c, DATA_OFFSET as u32), Error::InvalidBounds);
    // Signature slot overlapping host-patched flcn_acr_desc_v1 fields [0x214, 0x268).
    rejects(
        |f| put(f, 0x140, (OS_DATA + 0x258) as u32),
        Error::InvalidBounds,
    );
    rejects(
        |f| put(f, 0x140, (OS_DATA + 0x210) as u32),
        Error::InvalidBounds,
    );
    // Overlapping block-padded IMEM segments.
    rejects(|f| put(f, 0x148 + 0x04, 0x104), Error::InvalidBounds);
}

#[test]
fn gv11b_patch_acr_desc_v1_fields() {
    let mut f = acr_file();
    let img = parse_hs_acr_image(&f).unwrap();
    let d = img.desc_file_offset();
    for b in &mut f[d..d + ACR_DESC_V1_BYTES] {
        *b = 0xaa;
    }
    patch_acr_desc_v1(&mut f, &img, 0xf_1234_5000, 0x4600).unwrap();
    let desc = &f[d..d + ACR_DESC_V1_BYTES];
    assert_eq!(
        get(desc, 0x210),
        0xaaaa_aaaa,
        "wpr_region_id untouched (nvgpu GV11B never writes it)"
    );
    assert_eq!(get(desc, 0x214), 0);
    assert_eq!(get(desc, 0x218), 0xaaaa_aaaa, "mmu_memory_range untouched");
    assert_eq!(get(desc, 0x21c), 1);
    assert!(desc[0x220..0x258].iter().all(|b| *b == 0));
    assert_eq!(get(desc, 0x258), 0x4600);
    assert_eq!(get(desc, 0x25c), 0xaaaa_aaaa);
    assert_eq!(get64(desc, 0x260), 0xf_1234_5000);
    assert_eq!(get(desc, 0x268), 0xaaaa_aaaa, "vpr_desc untouched");
    assert_eq!(
        f[d + ACR_DESC_V1_BYTES],
        ((OS_DATA + ACR_DESC_V1_BYTES) as u8) | 1
    );

    assert_eq!(
        patch_acr_desc_v1(&mut f, &img, (1 << 40) - 0x1000, 0x2000),
        Err(Error::DmaOutOfRange)
    );
    assert_eq!(
        patch_acr_desc_v1(&mut f[..0x2e00], &img, 0, 1),
        Err(Error::Truncated)
    );
}

const BL_SIZE: usize = 0x100;

struct Fw {
    bl: Vec<u8>,
    inst: Vec<u8>,
    data: Vec<u8>,
    sig: Vec<u8>,
}

fn fw_bytes(id: u8) -> Fw {
    let mut sig = vec![id; TEGRA_LS_SIG_BYTES];
    put(&mut sig, 0x48, 0x77);
    put(&mut sig, 0x50, 1);
    Fw {
        bl: vec![0xb0 | id; BL_SIZE],
        inst: vec![0xc0 | id; 0x1004],
        data: vec![0xd0 | id; 0x204],
        sig,
    }
}

fn ls<'a>(id: LsFalcon, imem: u32, fw: &'a Fw) -> LsFalconFw<'a> {
    LsFalconFw {
        id,
        desc: FalconCtxswDesc {
            start_offset: 0,
            size: BL_SIZE as u32,
            imem_offset: imem,
            entry_point: imem,
        },
        bootloader: &fw.bl,
        inst: &fw.inst,
        data: &fw.data,
        sig: &fw.sig,
    }
}

const WPR: Wpr1 = Wpr1 {
    start: 0x2_0000_0000,
    end: 0x2_0040_0000,
};

#[test]
fn gv11b_compose_wpr_blob_layout() {
    let (g, e) = (fw_bytes(3), fw_bytes(2));
    let falcons = [
        ls(LsFalcon::Gpccs, 0x3400, &g),
        ls(LsFalcon::Fecs, 0x7e00, &e),
    ];
    let mut out = vec![0xeeu8; 0x5000];
    let blob = compose_wpr_blob(&mut out, &falcons, &WPR).unwrap();
    assert_eq!(blob.size, 0x4600);
    assert_eq!(blob.count, 2);
    assert!(out[0x4600..].iter().all(|b| *b == 0xee));

    // wpr_header_v1[]: GPCCS, FECS, terminator.
    assert_eq!(
        (0..6).map(|i| get(&out, i * 4)).collect::<Vec<_>>(),
        [3, 0x100, 0, 0, 1, 1]
    );
    assert_eq!(
        (6..12).map(|i| get(&out, i * 4)).collect::<Vec<_>>(),
        [2, 0x2600, 0, 0, 1, 1]
    );
    assert_eq!(get(&out, 48), WPR_HEADER_V1_TERMINATOR);
    assert!(out[52..0x100].iter().all(|b| *b == 0));

    let gp = blob.lsb[0].unwrap();
    assert_eq!(
        gp,
        LsbPlacement {
            lsb_offset: 0x100,
            ucode_off: 0x1000,
            ucode_size: 0x1200,
            data_size: 0x300,
            bl_code_size: 0x100,
            bl_imem_off: 0x3400,
            bl_data_off: 0x2500,
            bl_data_size: 0x100,
            app_code_off: 0x100,
            app_code_size: 0x1100,
            app_data_off: 0x1200,
            app_data_size: 0x300,
            flags: 1 << 3,
        }
    );
    let fe = blob.lsb[1].unwrap();
    assert_eq!(
        (fe.lsb_offset, fe.ucode_off, fe.bl_data_off, fe.flags),
        (0x2600, 0x3000, 0x4500, 0)
    );
    // lsb_header_v1 app sizes are 256-B aligned for FECS too
    // (`lsf_gen_wpr_requirements`); only the BL descriptor keeps raw sizes.
    assert_eq!((fe.app_code_size, fe.app_data_size), (0x1100, 0x300));

    // lsb_header_v1: 108-B sig, falcon_id overwritten, zero pad to 192, tail.
    let lsb = &out[0x2600..0x2600 + LSB_HEADER_V1_BYTES];
    assert!(lsb[..0x48].iter().all(|b| *b == 2));
    assert_eq!(get(lsb, 0x48), 2);
    assert_eq!(get(lsb, 0x50), 1);
    assert!(lsb[TEGRA_LS_SIG_BYTES..LSF_SIGNATURE_V1_BYTES]
        .iter()
        .all(|b| *b == 0));
    let tail: Vec<u32> = (0..12).map(|i| get(lsb, 192 + i * 4)).collect();
    assert_eq!(
        tail,
        [0x3000, 0x1200, 0x300, 0x100, 0x7e00, 0x4500, 0x100, 0x100, 0x1100, 0x1200, 0x300, 0]
    );
    assert_eq!(get(&out, 0x100 + 0x48), 3);
    assert_eq!(get(&out, 0x100 + 192 + 44), 8);

    // [BL | inst | data] image with zero padding between segments.
    assert!(out[0x3000..0x3100].iter().all(|b| *b == 0xb2));
    assert!(out[0x3100..0x4104].iter().all(|b| *b == 0xc2));
    assert!(out[0x4104..0x4200].iter().all(|b| *b == 0));
    assert!(out[0x4200..0x4404].iter().all(|b| *b == 0xd2));
    assert!(out[0x4404..0x4500].iter().all(|b| *b == 0));

    // flcn_bl_dmem_desc_v2 (84 B) at bl_data_off, WPR-relative DMA bases.
    let bl = &out[0x4500..0x4600];
    assert!(bl[..0x24].iter().all(|b| *b == 0));
    assert_eq!(get64(bl, 0x24), WPR.start + 0x3100);
    assert_eq!(get(bl, 0x2c), 0);
    assert_eq!(get(bl, 0x30), 0x1004);
    assert_eq!(get(bl, 0x34), 0);
    assert_eq!(get(bl, 0x38), 0);
    assert_eq!(get(bl, 0x3c), 0);
    assert_eq!(get64(bl, 0x40), WPR.start + 0x4200);
    assert_eq!(get(bl, 0x48), 0x204);
    assert!(bl[0x4c..].iter().all(|b| *b == 0));
    let gbl = &out[0x2500..0x2600];
    assert_eq!(get64(gbl, 0x24), WPR.start + 0x1100);
    assert_eq!(get(gbl, 0x30), 0x1100);
    assert_eq!(get64(gbl, 0x40), WPR.start + 0x2200);
    assert_eq!(get(gbl, 0x48), 0x300);
}

#[test]
fn gv11b_compose_wpr_blob_rejects_bad_inputs() {
    let (g, e) = (fw_bytes(3), fw_bytes(2));
    let mut out = vec![0u8; 0x5000];
    let one = [ls(LsFalcon::Fecs, 0x7e00, &e)];
    assert_eq!(compose_wpr_blob(&mut out, &one, &WPR).unwrap().size, 0x2600);
    assert_eq!(
        compose_wpr_blob(&mut out, &[], &WPR),
        Err(Error::InvalidFalcons)
    );

    let dup = [ls(LsFalcon::Fecs, 0, &e), ls(LsFalcon::Fecs, 0, &g)];
    assert_eq!(
        compose_wpr_blob(&mut out, &dup, &WPR),
        Err(Error::InvalidFalcons)
    );

    let three = [one[0], one[0], one[0]];
    assert_eq!(
        compose_wpr_blob(&mut out, &three, &WPR),
        Err(Error::InvalidFalcons)
    );

    let mut bad = fw_bytes(2);
    bad.sig = vec![0; LSF_SIGNATURE_V1_BYTES];
    let f = [ls(LsFalcon::Fecs, 0, &bad)];
    assert_eq!(
        compose_wpr_blob(&mut out, &f, &WPR),
        Err(Error::InvalidFalcons)
    );

    let mut bad = fw_bytes(2);
    bad.inst.clear();
    let f = [ls(LsFalcon::Fecs, 0, &bad)];
    assert_eq!(
        compose_wpr_blob(&mut out, &f, &WPR),
        Err(Error::InvalidFalcons)
    );

    let mut bad = fw_bytes(2);
    bad.data.clear();
    let f = [ls(LsFalcon::Fecs, 0, &bad)];
    assert_eq!(
        compose_wpr_blob(&mut out, &f, &WPR),
        Err(Error::InvalidFalcons)
    );

    let mut bad = fw_bytes(2);
    bad.bl.truncate(0x80);
    let f = [ls(LsFalcon::Fecs, 0, &bad)];
    assert_eq!(
        compose_wpr_blob(&mut out, &f, &WPR),
        Err(Error::InvalidFalcons)
    );

    assert_eq!(
        compose_wpr_blob(&mut out[..0x25ff], &one, &WPR),
        Err(Error::BufferTooSmall)
    );
    let small = Wpr1 {
        start: WPR.start,
        end: WPR.start + 0x2000,
    };
    assert_eq!(
        compose_wpr_blob(&mut out, &one, &small),
        Err(Error::InvalidWpr)
    );
    let inverted = Wpr1 {
        start: WPR.end,
        end: WPR.start,
    };
    assert_eq!(
        compose_wpr_blob(&mut out, &one, &inverted),
        Err(Error::InvalidWpr)
    );
    let high = Wpr1 {
        start: (1 << 40) - 0x2_0000,
        end: (1 << 40) + 0x10_0000,
    };
    assert_eq!(
        compose_wpr_blob(&mut out, &one, &high),
        Err(Error::DmaOutOfRange)
    );
}

/// Netlist FECS/GPCCS regions are not word multiples on real L4T images: the
/// LSB tail rounds to 256 B, the BL descriptor keeps `app_resident_*` (raw for
/// FECS, 256-B aligned for GPCCS) and the image pads with zeros.
#[test]
fn gv11b_compose_wpr_blob_variable_length_regions() {
    let mut out = vec![0xeeu8; 0x5000];
    let mut e = fw_bytes(2);
    e.inst.resize(0x1002, 0xc2);
    e.data.resize(0x201, 0xd2);
    let f = [ls(LsFalcon::Fecs, 0x7e00, &e)];
    let blob = compose_wpr_blob(&mut out, &f, &WPR).unwrap();
    assert_eq!(blob.size, 0x2600);
    let p = blob.lsb[0].unwrap();
    assert_eq!((p.ucode_size, p.data_size), (0x1200, 0x300));
    assert_eq!((p.app_code_size, p.app_data_size), (0x1100, 0x300));
    let bl = p.bl_data_off as usize;
    assert_eq!(get64(&out, bl + 0x24), WPR.start + 0x1100);
    assert_eq!(get(&out, bl + 0x30), 0x1002);
    assert_eq!(get64(&out, bl + 0x40), WPR.start + 0x2200);
    assert_eq!(get(&out, bl + 0x48), 0x201);
    assert!(out[0x1100..0x2102].iter().all(|b| *b == 0xc2));
    assert!(out[0x2102..0x2200].iter().all(|b| *b == 0));
    assert!(out[0x2200..0x2401].iter().all(|b| *b == 0xd2));
    assert!(out[0x2401..0x2500].iter().all(|b| *b == 0));

    let mut g = fw_bytes(3);
    g.inst.resize(0x1002, 0xc3);
    g.data.resize(0x201, 0xd3);
    let f = [ls(LsFalcon::Gpccs, 0x3400, &g)];
    let p = compose_wpr_blob(&mut out, &f, &WPR).unwrap().lsb[0].unwrap();
    assert_eq!((p.app_code_size, p.app_data_size), (0x1100, 0x300));
    let bl = p.bl_data_off as usize;
    assert_eq!(get(&out, bl + 0x30), 0x1100);
    assert_eq!(get(&out, bl + 0x48), 0x300);
}

#[test]
fn gv11b_validate_nonwpr_blob() {
    let below = WPR.start - 0x10_0000;
    assert_eq!(validate_nonwpr_blob(below, 0x4600, &WPR), Ok(()));
    assert_eq!(validate_nonwpr_blob(WPR.end, 0x4600, &WPR), Ok(()));
    assert_eq!(
        validate_nonwpr_blob(WPR.start - 0x4600, 0x4600, &WPR),
        Ok(())
    );
    assert_eq!(
        validate_nonwpr_blob(WPR.start - 0x4000, 0x4600, &WPR),
        Err(Error::InvalidWpr),
        "blob tail inside WPR1"
    );
    assert_eq!(
        validate_nonwpr_blob(WPR.start + 0x1000, 0x4600, &WPR),
        Err(Error::InvalidWpr),
        "blob inside WPR1"
    );
    assert_eq!(
        validate_nonwpr_blob(WPR.end - 0x1000, 0x4600, &WPR),
        Err(Error::InvalidWpr),
        "blob head inside WPR1"
    );
    assert_eq!(
        validate_nonwpr_blob(0x1000, (WPR.size() + 1) as u32, &WPR),
        Err(Error::InvalidWpr),
        "blob larger than WPR1"
    );
    assert_eq!(
        validate_nonwpr_blob(below, 0, &WPR),
        Err(Error::InvalidBounds)
    );
    assert_eq!(
        validate_nonwpr_blob(0, 0x4600, &WPR),
        Err(Error::InvalidBounds)
    );
    assert_eq!(
        validate_nonwpr_blob((1 << 40) - 0x1000, 0x4600, &WPR),
        Err(Error::DmaOutOfRange)
    );
    let unaligned = Wpr1 {
        start: WPR.start + 0x1000,
        end: WPR.end,
    };
    assert_eq!(
        validate_nonwpr_blob(below, 0x4600, &unaligned),
        Err(Error::InvalidWpr)
    );
}

const NCOH_INST: PmuInstBlock = PmuInstBlock {
    phys: 0x1_2345_6000,
    aperture: SysAperture::SystemNoncoherent,
};

fn run_with(m: &mut Mock, image: AcrImage, inst: &PmuInstBlock) -> (Result<AcrStatus, Error>, u32) {
    let f = acr_file();
    let img = parse_hs_acr_image(&f).unwrap();
    let mut delays = 0u32;
    let r = run_pmu_hs_acr(m, |us| delays += us, &f, &img, image, inst);
    (r, delays)
}

fn run(m: &mut Mock, inst: &PmuInstBlock) -> (Result<AcrStatus, Error>, u32) {
    run_with(m, AcrImage::Prod, inst)
}

#[test]
fn gv11b_run_pmu_hs_acr_boot_sequence() {
    let mut m = Mock::pmu(0);
    m.regs.insert(PMU_ITFEN, 0x10);
    m.regs.insert(PMU_ENGINE, 0x100);
    let (r, delays) = run(&mut m, &NCOH_INST);
    let status = r.unwrap();
    assert_eq!(status.mailbox0, 0);
    assert_eq!(delays, RESET_HOLD_US);

    assert_eq!(m.writes_to(PMU_ENGINE), [0x101, 0x100]);
    let fbif: Vec<u32> = (0..5).map(|i| m.writes_to(0x10_ae00 + 4 * i)[0]).collect();
    assert_eq!(fbif, [6, 0, 6, 5, 6]);
    assert_eq!(m.writes_to(PMU_ITFEN), [0x11]);
    assert_eq!(
        m.writes_to(PMU_NEW_INSTBLK),
        [0x12_3456 | 1 << 30 | 3 << 28]
    );
    assert_eq!(m.writes_to(PMU_IMEMC), [1 << 24, 1 << 24 | 1 << 28 | 0x100]);
    assert_eq!(m.writes_to(PMU_IMEMT), (0..0x2c).collect::<Vec<u32>>());
    assert_eq!(m.writes_to(PMU_IMEMD).len(), 0x2c00 / 4);
    assert_eq!(m.writes_to(PMU_DMEMC), [1 << 24]);
    let dmem = m.writes_to(PMU_DMEMD);
    assert_eq!(dmem.len(), 0x1200 / 4);
    let f = acr_file();
    assert_eq!(dmem[0], get(&f, DATA_OFFSET + OS_DATA));
    let slot_word = (0x3d00 - OS_DATA) / 4;
    assert_eq!(
        &dmem[slot_word..slot_word + 4],
        &[0x1111_0000, 0x1111_0001, 0x1111_0002, 0x1111_0003]
    );

    let order = [
        m.index_of(PMU_ENGINE, 0x100),
        m.index_of(PMU_NEW_INSTBLK, 0x12_3456 | 1 << 30 | 3 << 28),
        m.index_of(PMU_DMEMC, 1 << 24),
        m.index_of(PMU_MAILBOX0, ACR_MAILBOX0_SENTINEL),
        m.index_of(PMU_DMACTL, 0),
        m.index_of(PMU_BOOTVEC, 0),
        m.index_of(PMU_CPUCTL, CPUCTL_STARTCPU),
    ];
    assert!(order.windows(2).all(|w| w[0] < w[1]), "{order:?}");
    assert_eq!(*m.writes.last().unwrap(), (PMU_CPUCTL, CPUCTL_STARTCPU));
}

#[test]
fn gv11b_run_pmu_hs_acr_coherent_aperture() {
    let mut m = Mock::pmu(0);
    let inst = PmuInstBlock {
        phys: 0xff_ffff_f000,
        aperture: SysAperture::SystemCoherent,
    };
    assert!(run(&mut m, &inst).0.is_ok());
    let fbif: Vec<u32> = (0..5).map(|i| m.writes_to(0x10_ae00 + 4 * i)[0]).collect();
    assert_eq!(fbif, [5, 0, 5, 5, 6]);
    assert_eq!(
        m.writes_to(PMU_NEW_INSTBLK),
        [0x0fff_ffff | 1 << 30 | 2 << 28]
    );
}

#[test]
fn gv11b_hs_acr_signature_patching_prod_and_dbg() {
    let mut f = acr_file();
    let img = parse_hs_acr_image(&f).unwrap();
    patch_hs_signature(&mut f, &img, AcrImage::Dbg).unwrap();
    let slot = DATA_OFFSET + img.sig_patch_loc as usize;
    assert_eq!(&f[slot..slot + 16], &f[0x120..0x130]);

    patch_hs_signature(&mut f, &img, AcrImage::Prod).unwrap();
    assert_eq!(&f[slot..slot + 16], &f[0x130..0x140]);
    assert_eq!(
        patch_hs_signature(&mut f[..slot + 8], &img, AcrImage::Prod),
        Err(Error::Truncated)
    );

    let mut m = Mock::pmu(0);
    assert!(run_with(&mut m, AcrImage::Dbg, &NCOH_INST).0.is_ok());
    let dmem = m.writes_to(PMU_DMEMD);
    let slot_word = (0x3d00 - OS_DATA) / 4;
    assert_eq!(
        &dmem[slot_word..slot_word + 4],
        &[0xdddd_0000, 0xdddd_0001, 0xdddd_0002, 0xdddd_0003]
    );
}

#[test]
fn gv11b_hs_acr_honors_nonzero_and_gapped_imem_offsets() {
    let mut f = acr_file();
    // Place non_sec_code at 0x100 (0x100 B) and secure app_code at 0x300 (0x2900 B).
    put(&mut f, 0x148, 0x100);
    put(&mut f, 0x148 + 0x14, 0x300);
    put(&mut f, 0x148 + 0x18, 0x2900);
    let img = parse_hs_acr_image(&f).unwrap();

    let mut m = Mock::pmu(0);
    // Exact fit: 0x300 + 0x2900 = 0x2c00 (0x2c blocks).
    m.regs.insert(PMU_HWCFG, 0x2c | (0x40 << 9));
    assert!(run_pmu_hs_acr(&mut m, |_| {}, &f, &img, AcrImage::Prod, &NCOH_INST).is_ok());
    assert_eq!(
        m.writes_to(PMU_IMEMC),
        [1 << 24 | 0x100, 1 << 24 | 1 << 28 | 0x300]
    );
    assert_eq!(m.writes_to(PMU_BOOTVEC), [0x100]);

    // Declared app_code end (0x2c00) exceeds IMEM capacity (0x2b00), even though
    // packed segment sizes (0x100 + 0x2900 = 0x2a00) would have fit.
    let mut m = Mock::pmu(0);
    m.regs.insert(PMU_HWCFG, 0x2b | (0x40 << 9));
    assert_eq!(
        run_pmu_hs_acr(&mut m, |_| {}, &f, &img, AcrImage::Prod, &NCOH_INST),
        Err(Error::ImemTooSmall)
    );
}

#[test]
fn gv11b_run_pmu_hs_acr_failures() {
    let mut m = Mock::pmu(0x12);
    m.regs.insert(PMU_MAILBOX1, 0x34);
    m.regs.insert(PMU_ECC_STATUS, 0x56);
    let status = AcrStatus {
        mailbox0: 0x12,
        mailbox1: 0,
        bar0_error: 0,
        ecc_status: 0x56,
    };
    assert_eq!(run(&mut m, &NCOH_INST).0, Err(Error::AcrFailed(status)));

    let mut m = Mock::pmu(0);
    m.bar0_error = 0x1;
    assert_eq!(
        run(&mut m, &NCOH_INST).0,
        Err(Error::AcrFailed(AcrStatus {
            mailbox0: 0,
            mailbox1: 0,
            bar0_error: 0x1,
            ecc_status: 0,
        }))
    );
    // Nonzero BAR0 fault was acknowledged by W1C write-back so a healthy retry succeeds.
    assert_eq!(m.writes_to(PMU_BAR0_ERROR_STATUS), [0x1]);
    assert!(run(&mut m, &NCOH_INST).0.is_ok());

    // Zero BAR0 status must not emit a write to PMU_BAR0_ERROR_STATUS.
    let mut m = Mock::pmu(0);
    assert!(run(&mut m, &NCOH_INST).0.is_ok());
    assert!(m.writes_to(PMU_BAR0_ERROR_STATUS).is_empty());

    // A failing BAR0 status write-back must not mask the captured AcrFailed status.
    let mut m = Mock::pmu(0);
    m.bar0_error = 0x5;
    m.fail_write = Some((PMU_BAR0_ERROR_STATUS, TEST_ERR_TIMEOUT));
    assert_eq!(
        run(&mut m, &NCOH_INST).0,
        Err(Error::AcrFailed(AcrStatus {
            mailbox0: 0,
            mailbox1: 0,
            bar0_error: 0x5,
            ecc_status: 0,
        }))
    );

    // Timeout with unconfirmed reset readback reports HaltTimeoutUnquiesced.
    let mut m = Mock::pmu(0);
    m.halt = false;
    m.fail_engine_readback = true;
    assert_eq!(
        run(&mut m, &NCOH_INST).0,
        Err(Error::HaltTimeoutUnquiesced(QuiesceFailure::Io(
            TEST_ERR_TIMEOUT
        )))
    );

    let mut m = Mock::pmu(0);
    m.halt = false;
    m.drop_engine_reset_bit = true;
    assert_eq!(
        run(&mut m, &NCOH_INST).0,
        Err(Error::HaltTimeoutUnquiesced(
            QuiesceFailure::ResetNotAsserted(0)
        ))
    );

    // PRI error readbacks must be rejected even when ENGINE_RESET bit 0 happens to be set.
    for bad in [0xbad0_0001u32, 0xbadf_0001, 0xffff_ffff] {
        let mut m = Mock::pmu(0);
        m.halt = false;
        m.engine_readback_override = Some(bad);
        assert_eq!(
            run(&mut m, &NCOH_INST).0,
            Err(Error::HaltTimeoutUnquiesced(
                QuiesceFailure::ResetNotAsserted(bad)
            ))
        );
    }

    // Ordinary readback with ENGINE_RESET bit 0 set confirms reset.
    let mut m = Mock::pmu(0);
    m.halt = false;
    m.engine_readback_override = Some(0x1);
    assert_eq!(run(&mut m, &NCOH_INST).0, Err(Error::HaltTimeout));

    // STARTCPU write error triggers reset and reports quiesced vs unquiesced cleanly.
    let mut m = Mock::pmu(0);
    m.fail_write = Some((PMU_CPUCTL, TEST_ERR_GENERIC));
    assert_eq!(run(&mut m, &NCOH_INST).0, Err(Error::Io(TEST_ERR_GENERIC)));
    assert_eq!(m.writes_to(PMU_ENGINE), [ENGINE_RESET, 0, ENGINE_RESET]);

    let mut m = Mock::pmu(0);
    m.fail_write = Some((PMU_CPUCTL, TEST_ERR_GENERIC));
    m.drop_engine_reset_bit = true;
    assert_eq!(
        run(&mut m, &NCOH_INST).0,
        Err(Error::PostStartIoUnquiesced {
            cause: TEST_ERR_GENERIC,
            reset: QuiesceFailure::ResetNotAsserted(0),
        })
    );

    // Post-start CPUCTL poll error with failed reset preserves both errors.
    let mut m = Mock::pmu(0);
    m.fail_read_on = Some((PMU_CPUCTL, TEST_ERR_TIMEOUT));
    m.fail_engine_readback = true;
    assert_eq!(
        run(&mut m, &NCOH_INST).0,
        Err(Error::PostStartIoUnquiesced {
            cause: TEST_ERR_TIMEOUT,
            reset: QuiesceFailure::Io(TEST_ERR_TIMEOUT),
        })
    );

    // reset_pmu flushes both PMU_ENGINE writes with readbacks before delay and scrub poll.
    let mut m = Mock::pmu(0);
    reset_pmu(&mut m, &mut |_| {}).unwrap();
    assert_eq!(
        m.reads,
        [PMU_ENGINE, PMU_ENGINE, PMU_ENGINE, PMU_ENGINE, PMU_DMACTL]
    );
    assert_eq!(m.writes_to(PMU_ENGINE), [ENGINE_RESET, 0]);

    // Post-halt status-read I/O error asserts reset before reporting Io / PostStartIoUnquiesced.
    let mut m = Mock::pmu(0);
    m.fail_read_on = Some((PMU_MAILBOX0, TEST_ERR_TIMEOUT));
    assert_eq!(run(&mut m, &NCOH_INST).0, Err(Error::Io(TEST_ERR_TIMEOUT)));
    assert_eq!(m.writes_to(PMU_ENGINE), [ENGINE_RESET, 0, ENGINE_RESET]);

    let mut m = Mock::pmu(0);
    m.fail_read_on = Some((PMU_ECC_STATUS, TEST_ERR_TIMEOUT));
    m.drop_engine_reset_bit = true;
    assert_eq!(
        run(&mut m, &NCOH_INST).0,
        Err(Error::PostStartIoUnquiesced {
            cause: TEST_ERR_TIMEOUT,
            reset: QuiesceFailure::ResetNotAsserted(0),
        })
    );

    for ecc in [0x100u32, 0x200] {
        let mut m = Mock::pmu(0);
        m.regs.insert(PMU_ECC_STATUS, ecc);
        assert!(matches!(
            run(&mut m, &NCOH_INST).0,
            Err(Error::AcrFailed(_))
        ));
    }

    let mut m = Mock::pmu(0);
    m.regs.insert(PMU_ECC_STATUS, 0x056);
    assert_eq!(run(&mut m, &NCOH_INST).0.unwrap().ecc_status, 0x056);

    let mut m = Mock::pmu(0);
    m.halt = false;
    let (r, delays) = run(&mut m, &NCOH_INST);
    assert_eq!(r, Err(Error::HaltTimeout));
    assert_eq!(delays, RESET_HOLD_US + HALT_POLLS * POLL_STEP_US);
    assert_eq!(m.writes.last(), Some(&(PMU_ENGINE, ENGINE_RESET)));

    let mut m = Mock::pmu(0);
    m.scrub_stuck = true;
    let (r, delays) = run(&mut m, &NCOH_INST);
    assert_eq!(r, Err(Error::ScrubTimeout));
    assert_eq!(delays, RESET_HOLD_US + SCRUB_POLLS * POLL_STEP_US);
    assert!(m.writes_to(PMU_CPUCTL).is_empty());

    let mut m = Mock::pmu(0);
    m.regs.insert(PMU_HWCFG, 0x2b | (0x40 << 9));
    assert_eq!(run(&mut m, &NCOH_INST).0, Err(Error::ImemTooSmall));
    m.regs.insert(PMU_HWCFG, 0x2c | (0x11 << 9));
    assert_eq!(run(&mut m, &NCOH_INST).0, Err(Error::DmemTooSmall));
    assert!(m.writes_to(PMU_IMEMC).is_empty());

    let mut m = Mock::pmu(0);
    let unaligned = PmuInstBlock {
        phys: 0x1_0000_0800,
        ..NCOH_INST
    };
    assert_eq!(run(&mut m, &unaligned).0, Err(Error::InvalidBounds));
    let mut m = Mock::pmu(0);
    let high = PmuInstBlock {
        phys: 1 << 40,
        ..NCOH_INST
    };
    assert_eq!(run(&mut m, &high).0, Err(Error::DmaOutOfRange));
    assert!(m.writes_to(PMU_IMEMC).is_empty());

    // Initial PRI error on PMU_ENGINE must abort assert_pmu_reset without writing fault bits back.
    for bad in [0xbad0_0000u32, u32::MAX] {
        let mut m = Mock::default();
        m.regs.insert(PMU_ENGINE, bad);
        assert_eq!(
            assert_pmu_reset(&mut m),
            Err(QuiesceFailure::ResetNotAsserted(bad))
        );
        assert!(m.writes.is_empty());
    }

    // PRI error readback on PMU_CPUCTL must trigger assert_pmu_reset rather than reporting AcrFailed.
    for bad in [u32::MAX, 0xbad0_0010u32] {
        let mut m = Mock::pmu(0);
        m.cpuctl_after_start_override = Some(bad);
        assert_eq!(run(&mut m, &NCOH_INST).0, Err(Error::Io(GENERIC)));
        assert_eq!(m.writes_to(PMU_ENGINE), [ENGINE_RESET, 0, ENGINE_RESET]);

        let mut m = Mock::pmu(0);
        m.cpuctl_after_start_override = Some(bad);
        m.drop_engine_reset_bit = true;
        assert_eq!(
            run(&mut m, &NCOH_INST).0,
            Err(Error::PostStartIoUnquiesced {
                cause: GENERIC,
                reset: QuiesceFailure::ResetNotAsserted(0),
            })
        );
    }

    // PRI fault on each of the 4 PMU_ENGINE reads in reset_pmu aborts cleanly before scrub poll.
    for bad in [0xbad0_0000u32, u32::MAX] {
        for fault_idx in 0..4usize {
            let mut m = Mock::pmu(0);
            m.pmu_engine_fault_at = Some((fault_idx, bad));
            let mut delays = 0u32;
            assert_eq!(
                reset_pmu(&mut m, &mut |us| delays += us),
                Err(Error::Io(GENERIC))
            );
            assert!(!m.reads.contains(&PMU_DMACTL));
            match fault_idx {
                0 => {
                    assert!(m.writes.is_empty());
                    assert_eq!(delays, 0);
                }
                1 => {
                    assert_eq!(m.writes_to(PMU_ENGINE), [ENGINE_RESET]);
                    assert_eq!(delays, 0);
                }
                2 => {
                    assert_eq!(m.writes_to(PMU_ENGINE), [ENGINE_RESET]);
                    assert_eq!(delays, RESET_HOLD_US);
                }
                3 => {
                    assert_eq!(m.writes_to(PMU_ENGINE), [ENGINE_RESET, 0]);
                    assert_eq!(delays, RESET_HOLD_US);
                }
                _ => unreachable!(),
            }
        }

        // PRI fault on PMU_ITFEN in modify() aborts before writing PMU_ITFEN or PMU_NEW_INSTBLK.
        let mut m = Mock::pmu(0);
        m.regs.insert(PMU_ITFEN, bad);
        let mut published = false;
        let f = acr_file();
        let img = parse_hs_acr_image(&f).unwrap();
        assert_eq!(
            run_pmu_hs_acr_with_publish(
                &mut m,
                |_| {},
                &f,
                &img,
                AcrImage::Prod,
                &NCOH_INST,
                || published = true
            ),
            Err(Error::Io(GENERIC))
        );
        assert!(!published);
        assert!(m.writes_to(PMU_ITFEN).is_empty());
        assert!(m.writes_to(PMU_NEW_INSTBLK).is_empty());
    }

    // Post-halt PRI faults on mailbox1, bar0_error, and ecc_status assert PMU reset
    // before assembling AcrStatus or emitting any W1C writeback.
    for bad in [u32::MAX, 0xbad0_0000u32] {
        let mut m = Mock::pmu(0);
        m.mailbox1_after_start_override = Some(bad);
        assert_eq!(run(&mut m, &NCOH_INST).0, Err(Error::Io(GENERIC)));
        assert_eq!(m.writes_to(PMU_ENGINE), [ENGINE_RESET, 0, ENGINE_RESET]);

        let mut m = Mock::pmu(0);
        m.mailbox1_after_start_override = Some(bad);
        m.drop_engine_reset_bit = true;
        assert_eq!(
            run(&mut m, &NCOH_INST).0,
            Err(Error::PostStartIoUnquiesced {
                cause: GENERIC,
                reset: QuiesceFailure::ResetNotAsserted(0),
            })
        );

        let mut m = Mock::pmu(0);
        m.regs.insert(PMU_ECC_STATUS, bad);
        assert_eq!(run(&mut m, &NCOH_INST).0, Err(Error::Io(GENERIC)));
        assert_eq!(m.writes_to(PMU_ENGINE), [ENGINE_RESET, 0, ENGINE_RESET]);

        let mut m = Mock::pmu(0);
        m.regs.insert(PMU_ECC_STATUS, bad);
        m.drop_engine_reset_bit = true;
        assert_eq!(
            run(&mut m, &NCOH_INST).0,
            Err(Error::PostStartIoUnquiesced {
                cause: GENERIC,
                reset: QuiesceFailure::ResetNotAsserted(0),
            })
        );

        let mut m = Mock::pmu(0);
        m.bar0_error = bad;
        assert_eq!(run(&mut m, &NCOH_INST).0, Err(Error::Io(GENERIC)));
        assert!(m.writes_to(PMU_BAR0_ERROR_STATUS).is_empty());
        assert_eq!(m.writes_to(PMU_ENGINE), [ENGINE_RESET, 0, ENGINE_RESET]);

        let mut m = Mock::pmu(0);
        m.bar0_error = bad;
        m.drop_engine_reset_bit = true;
        assert_eq!(
            run(&mut m, &NCOH_INST).0,
            Err(Error::PostStartIoUnquiesced {
                cause: GENERIC,
                reset: QuiesceFailure::ResetNotAsserted(0),
            })
        );
        assert!(m.writes_to(PMU_BAR0_ERROR_STATUS).is_empty());
    }

    // Stuck ENGINE_RESET readback after assert or deassert aborts reset_pmu cleanly before scrub poll.
    {
        let mut m = Mock::pmu(0);
        m.pmu_engine_fault_at = Some((1, 0));
        let mut delays = 0u32;
        assert_eq!(
            reset_pmu(&mut m, &mut |us| delays += us),
            Err(Error::Io(GENERIC))
        );
        assert_eq!(m.writes_to(PMU_ENGINE), [ENGINE_RESET]);
        assert_eq!(delays, 0);
        assert!(!m.reads.contains(&PMU_DMACTL));

        let mut m = Mock::pmu(0);
        m.pmu_engine_fault_at = Some((3, ENGINE_RESET));
        let mut delays = 0u32;
        assert_eq!(
            reset_pmu(&mut m, &mut |us| delays += us),
            Err(Error::Io(GENERIC))
        );
        assert_eq!(m.writes_to(PMU_ENGINE), [ENGINE_RESET, 0]);
        assert_eq!(delays, RESET_HOLD_US);
        assert!(!m.reads.contains(&PMU_DMACTL));
    }

    // PRI faults on PMU_HWCFG abort with Error::Io(GENERIC) without invoking on_publish.
    for bad in [u32::MAX, 0xbad0_0000u32] {
        let mut m = Mock::pmu(0);
        m.regs.insert(PMU_HWCFG, bad);
        let mut published = false;
        let f = acr_file();
        let img = parse_hs_acr_image(&f).unwrap();
        assert_eq!(
            run_pmu_hs_acr_with_publish(
                &mut m,
                |_| {},
                &f,
                &img,
                AcrImage::Prod,
                &NCOH_INST,
                || published = true
            ),
            Err(Error::Io(GENERIC))
        );
        assert!(!published);
        assert!(m.writes_to(PMU_NEW_INSTBLK).is_empty());
        assert!(m.writes_to(PMU_IMEMC).is_empty());
    }
}
