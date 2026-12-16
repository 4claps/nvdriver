//! Clean-room `#![no_std]` EDID 1.4 / CEA-861 mode parser and NVKMS timing
//! validator for `NVKMS_IOCTL_VALIDATE_MODE_INDEX` (`cmd = 7`) and
//! `NVKMS_IOCTL_VALIDATE_MODE` (`cmd = 8`).
//!
//! Designed for tiny kernel stack frames (`<= 256` B) with zero heap allocation
//! and zero `memcpy`/`memset` runtime dependencies.

use super::EINVAL;

/// Maximum pixel dimensions matching NVKMS / NvDisplay hardware limits.
pub const MAX_DISPLAY_WIDTH: u32 = 16384;
pub const MAX_DISPLAY_HEIGHT: u32 = 16384;
/// Maximum pixel clock in kHz (2.4 GHz covers 8K@60 / 4K@240 DSC).
pub const MAX_PIXEL_CLOCK_KHZ: u32 = 2_400_000;

/// Sync polarity / scan mode flags matching Linux DRM / NVKMS conventions.
pub const MODE_FLAG_PHSYNC: u32 = 1 << 0;
pub const MODE_FLAG_NHSYNC: u32 = 1 << 1;
pub const MODE_FLAG_PVSYNC: u32 = 1 << 2;
pub const MODE_FLAG_NVSYNC: u32 = 1 << 3;
pub const MODE_FLAG_INTERLACE: u32 = 1 << 4;

/// C-ABI mode timing descriptor shared with `nvidia_rs_modeset.c`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct NvkmsModeTiming {
    pub pixel_clock_khz: u32,
    pub hdisplay: u32,
    pub hsync_start: u32,
    pub hsync_end: u32,
    pub htotal: u32,
    pub vdisplay: u32,
    pub vsync_start: u32,
    pub vsync_end: u32,
    pub vtotal: u32,
    pub flags: u32,
    pub width_mm: u32,
    pub height_mm: u32,
    /// Per-timing EDID image dimensions for NvModeTimings, in millimeters.
    pub image_size_mm: [u16; 2],
    pub refresh_mhz: u32,
    pub preferred: u8,
    pub source: u8,
    pub pad: [u8; 2],
}

// NvKmsValidateModeIndexReply::NvKmsModeSource in the public 580 NVKMS ABI.
const MODE_SOURCE_EDID: u8 = 1;
const MODE_SOURCE_VESA: u8 = 2;

/// Fallback VESA modes exposed when an EDID has no parseable timings.
const FALLBACK_MODES: [NvkmsModeTiming; 5] = [
    NvkmsModeTiming {
        pixel_clock_khz: 148_500,
        hdisplay: 1920,
        hsync_start: 2008,
        hsync_end: 2052,
        htotal: 2200,
        vdisplay: 1080,
        vsync_start: 1084,
        vsync_end: 1089,
        vtotal: 1125,
        flags: MODE_FLAG_PHSYNC | MODE_FLAG_PVSYNC,
        width_mm: 530,
        height_mm: 300,
        image_size_mm: [0; 2],
        refresh_mhz: 60_000,
        preferred: 0,
        source: MODE_SOURCE_VESA,
        pad: [0; 2],
    },
    NvkmsModeTiming {
        pixel_clock_khz: 74_250,
        hdisplay: 1280,
        hsync_start: 1390,
        hsync_end: 1430,
        htotal: 1650,
        vdisplay: 720,
        vsync_start: 725,
        vsync_end: 730,
        vtotal: 750,
        flags: MODE_FLAG_PHSYNC | MODE_FLAG_PVSYNC,
        width_mm: 530,
        height_mm: 300,
        image_size_mm: [0; 2],
        refresh_mhz: 60_000,
        preferred: 0,
        source: MODE_SOURCE_VESA,
        pad: [0; 2],
    },
    NvkmsModeTiming {
        pixel_clock_khz: 65_000,
        hdisplay: 1024,
        hsync_start: 1048,
        hsync_end: 1184,
        htotal: 1344,
        vdisplay: 768,
        vsync_start: 771,
        vsync_end: 777,
        vtotal: 806,
        flags: MODE_FLAG_NHSYNC | MODE_FLAG_NVSYNC,
        width_mm: 530,
        height_mm: 300,
        image_size_mm: [0; 2],
        refresh_mhz: 60_004,
        preferred: 0,
        source: MODE_SOURCE_VESA,
        pad: [0; 2],
    },
    NvkmsModeTiming {
        pixel_clock_khz: 40_000,
        hdisplay: 800,
        hsync_start: 840,
        hsync_end: 968,
        htotal: 1056,
        vdisplay: 600,
        vsync_start: 601,
        vsync_end: 605,
        vtotal: 628,
        flags: MODE_FLAG_PHSYNC | MODE_FLAG_PVSYNC,
        width_mm: 530,
        height_mm: 300,
        image_size_mm: [0; 2],
        refresh_mhz: 60_317,
        preferred: 0,
        source: MODE_SOURCE_VESA,
        pad: [0; 2],
    },
    NvkmsModeTiming {
        pixel_clock_khz: 25_175,
        hdisplay: 640,
        hsync_start: 656,
        hsync_end: 752,
        htotal: 800,
        vdisplay: 480,
        vsync_start: 490,
        vsync_end: 492,
        vtotal: 525,
        flags: MODE_FLAG_NHSYNC | MODE_FLAG_NVSYNC,
        width_mm: 530,
        height_mm: 300,
        image_size_mm: [0; 2],
        refresh_mhz: 59_940,
        preferred: 0,
        source: MODE_SOURCE_VESA,
        pad: [0; 2],
    },
];

const fn edid_raster(
    pixel_clock_khz: u32,
    [hdisplay, hsync_start, hsync_end, htotal]: [u32; 4],
    [vdisplay, vsync_start, vsync_end, vtotal]: [u32; 4],
    flags: u32,
) -> NvkmsModeTiming {
    let fields = if flags & MODE_FLAG_INTERLACE != 0 {
        2
    } else {
        1
    };
    NvkmsModeTiming {
        pixel_clock_khz,
        hdisplay,
        hsync_start,
        hsync_end,
        htotal,
        vdisplay,
        vsync_start,
        vsync_end,
        vtotal,
        flags,
        width_mm: 0,
        height_mm: 0,
        image_size_mm: [0; 2],
        refresh_mhz: compute_refresh_mhz(pixel_clock_khz * fields, htotal, vtotal),
        preferred: 0,
        source: MODE_SOURCE_EDID,
        pad: [0; 2],
    }
}

// E-EDID A2 Table 3.18, with the raster and polarities from VESA DMT 1.0 Rev. 13.
// The mask is EDID bytes 35 and 36 in wire order. Keep the three previously
// enumerated modes first. The remaining IBM and Apple bits have no DMT entry.
#[rustfmt::skip]
const ESTABLISHED_DMT: [(u16, NvkmsModeTiming); 12] = {
    const NEG: u32 = MODE_FLAG_NHSYNC | MODE_FLAG_NVSYNC;
    const POS: u32 = MODE_FLAG_PHSYNC | MODE_FLAG_PVSYNC;
    [
        (0x0008, FALLBACK_MODES[2]), // DMT 10h
        (0x0100, FALLBACK_MODES[3]), // DMT 09h
        (0x2000, FALLBACK_MODES[4]), // DMT 04h
        // 580.178.04 _nv000614kms excludes the eight-pixel/line borders
        // from the sync positions. _nv003336kms keeps the established
        // table's 72 Hz rate instead of recomputing it from the clock.
        (0x0800, NvkmsModeTiming {
            refresh_mhz: 72_000,
            ..standard_dmt(640, 480, 72).unwrap()
        }),
        (0x0400, edid_raster(31_500, [640, 656, 720, 840], [480, 481, 484, 500], NEG)),
        (0x0200, edid_raster(36_000, [800, 824, 896, 1024], [600, 601, 603, 625], POS)),
        (0x0080, edid_raster(50_000, [800, 856, 976, 1040], [600, 637, 643, 666], POS)),
        (0x0040, edid_raster(49_500, [800, 816, 896, 1056], [600, 601, 604, 625], POS)),
        (0x0010, edid_raster(44_900, [1024, 1032, 1208, 1264], [768, 768, 776, 817], POS | MODE_FLAG_INTERLACE)),
        (0x0004, edid_raster(75_000, [1024, 1048, 1184, 1328], [768, 771, 777, 806], NEG)),
        (0x0002, edid_raster(78_750, [1024, 1040, 1136, 1312], [768, 769, 772, 800], POS)),
        (0x0001, edid_raster(135_000, [1280, 1296, 1440, 1688], [1024, 1025, 1028, 1066], POS)),
    ]
};

/// Validates a 128-byte EDID base block header and checksum.
pub fn edid_base_block_valid(edid: &[u8]) -> bool {
    if edid.len() < 128 {
        return false;
    }
    const HEADER: [u8; 8] = [0x00, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0x00];
    let mut i = 0;
    while i < 8 {
        if edid[i] != HEADER[i] {
            return false;
        }
        i += 1;
    }
    let mut sum: u8 = 0;
    i = 0;
    while i < 128 {
        sum = sum.wrapping_add(edid[i]);
        i += 1;
    }
    sum == 0
}

/// Rounds the refresh rate to the nearest milli-Hz from the pixel clock (kHz) and raster totals.
pub const fn compute_refresh_mhz(pclk_khz: u32, htotal: u32, vtotal: u32) -> u32 {
    if pclk_khz == 0 || htotal == 0 || vtotal == 0 {
        return 0;
    }
    let denom = (htotal as u64) * (vtotal as u64);
    let num = (pclk_khz as u64) * 1_000_000u64;
    ((num + denom / 2) / denom) as u32
}

/// Validates mode timings against hardware resolution and pixel-clock limits.
pub const fn validate_mode_timing(
    m: &NvkmsModeTiming,
    max_w: u32,
    max_h: u32,
    max_pclk_khz: u32,
) -> Result<(), i32> {
    if m.pixel_clock_khz == 0 || m.pixel_clock_khz > max_pclk_khz {
        return Err(EINVAL);
    }
    if m.hdisplay == 0 || m.hdisplay > max_w || m.vdisplay == 0 || m.vdisplay > max_h {
        return Err(EINVAL);
    }
    if m.hsync_start <= m.hdisplay || m.hsync_end <= m.hsync_start || m.htotal <= m.hsync_end {
        return Err(EINVAL);
    }
    if m.htotal > 0x7fff || m.vtotal > 0x7fff {
        return Err(EINVAL);
    }
    // Interlaced DMT 0Fh starts vertical sync at the end of the active image.
    if m.vsync_start < m.vdisplay
        || (m.vsync_start == m.vdisplay && m.flags & MODE_FLAG_INTERLACE == 0)
        || m.vsync_end <= m.vsync_start
        || m.vtotal <= m.vsync_end
    {
        return Err(EINVAL);
    }
    Ok(())
}

/// Decodes an 18-byte EDID Detailed Timing Descriptor (DTD) into `NvkmsModeTiming`.
pub fn parse_dtd(
    dtd: &[u8],
    fallback_w_mm: u32,
    fallback_h_mm: u32,
    preferred: bool,
) -> Option<NvkmsModeTiming> {
    if dtd.len() < 18 {
        return None;
    }
    let pclk_10khz = u16::from_le_bytes([dtd[0], dtd[1]]) as u32;
    if pclk_10khz == 0 {
        return None;
    }
    let pixel_clock_khz = pclk_10khz * 10;
    let hactive = (dtd[2] as u32) | (((dtd[4] as u32) & 0xf0) << 4);
    let hblank = (dtd[3] as u32) | (((dtd[4] as u32) & 0x0f) << 8);
    let vactive = (dtd[5] as u32) | (((dtd[7] as u32) & 0xf0) << 4);
    let vblank = (dtd[6] as u32) | (((dtd[7] as u32) & 0x0f) << 8);
    let hsync_off = (dtd[8] as u32) | (((dtd[11] as u32) & 0xc0) << 2);
    let hsync_width = (dtd[9] as u32) | (((dtd[11] as u32) & 0x30) << 4);
    let vsync_off = (((dtd[10] as u32) & 0xf0) >> 4) | (((dtd[11] as u32) & 0x0c) << 2);
    let vsync_width = ((dtd[10] as u32) & 0x0f) | (((dtd[11] as u32) & 0x03) << 4);
    let w_mm = (dtd[12] as u32) | (((dtd[14] as u32) & 0xf0) << 4);
    let h_mm = (dtd[13] as u32) | (((dtd[14] as u32) & 0x0f) << 8);

    let mut flags = 0u32;
    if (dtd[17] & 0x80) != 0 {
        flags |= MODE_FLAG_INTERLACE;
    }
    // E-EDID Table 3.22. Only digital sync uses the horizontal polarity bit.
    // In the 580 NVKMS raster representation, composite sync uses positive V.
    flags |= if dtd[17] & 0x10 != 0 && dtd[17] & 0x02 != 0 {
        MODE_FLAG_PHSYNC
    } else {
        MODE_FLAG_NHSYNC
    };
    flags |= if dtd[17] & 0x18 == 0x18 && dtd[17] & 0x04 == 0 {
        MODE_FLAG_NVSYNC
    } else {
        MODE_FLAG_PVSYNC
    };

    let interlaced = (flags & MODE_FLAG_INTERLACE) != 0;
    let hsync_start = hactive.saturating_add(hsync_off);
    let hsync_end = hsync_start.saturating_add(hsync_width);
    let htotal = hactive.saturating_add(hblank);
    // EDID DTDs encode vertical active/blank/sync in field lines for interlaced modes;
    // normalize interlaced vertical dimensions to full frame lines (matching drm_edid / NVKMS).
    let v_scale = if interlaced { 2u32 } else { 1u32 };
    let vdisplay_frame = vactive.saturating_mul(v_scale);
    let vsync_start = vdisplay_frame.saturating_add(vsync_off.saturating_mul(v_scale));
    let vsync_end = vsync_start.saturating_add(vsync_width.saturating_mul(v_scale));
    let vtotal = vdisplay_frame
        .saturating_add(vblank.saturating_mul(v_scale))
        .saturating_add(if interlaced { 1 } else { 0 });

    let timing = NvkmsModeTiming {
        pixel_clock_khz,
        hdisplay: hactive,
        hsync_start,
        hsync_end,
        htotal,
        vdisplay: vdisplay_frame,
        vsync_start,
        vsync_end,
        vtotal,
        flags,
        width_mm: if w_mm != 0 { w_mm } else { fallback_w_mm },
        height_mm: if h_mm != 0 { h_mm } else { fallback_h_mm },
        // 580.178.04 _nv003335kms packs both 12-bit DTD dimensions. Its
        // converter _nv000614kms suppresses these exact pairs. A raw width
        // of 1..=4 with a zero height passes through as (width, 0).
        image_size_mm: match (w_mm, h_mm) {
            (1, 1) | (5, 4) | (4, 3) | (15, 9) | (16, 9) | (16, 10) | (64, 27) | (256, 135) => {
                [0, 0]
            }
            (w, h) => [w as u16, h as u16],
        },
        // The odd full-frame total includes both half-lines. Count both fields
        // in the numerator so integer division cannot discard a half-line.
        refresh_mhz: compute_refresh_mhz(pixel_clock_khz * v_scale, htotal, vtotal),
        preferred: if preferred { 1 } else { 0 },
        source: MODE_SOURCE_EDID,
        pad: [0; 2],
    };
    if validate_mode_timing(
        &timing,
        MAX_DISPLAY_WIDTH,
        MAX_DISPLAY_HEIGHT,
        MAX_PIXEL_CLOCK_KHZ,
    )
    .is_ok()
    {
        Some(timing)
    } else {
        None
    }
}

/// Match VESA DMT 1.0 Rev. 13 by resolution and nominal rate, including the
/// reduced-blanking 120 Hz DMTs that have no assigned two-byte timing ID.
const fn standard_dmt(hdisplay: u32, vdisplay: u32, refresh_hz: u32) -> Option<NvkmsModeTiming> {
    const PP: u32 = MODE_FLAG_PHSYNC | MODE_FLAG_PVSYNC;
    const NN: u32 = MODE_FLAG_NHSYNC | MODE_FLAG_NVSYNC;
    const NP: u32 = MODE_FLAG_NHSYNC | MODE_FLAG_PVSYNC;
    const PN: u32 = MODE_FLAG_PHSYNC | MODE_FLAG_NVSYNC;
    let (pclk_khz, hsync_start, hsync_end, htotal, vsync_start, vsync_end, vtotal, flags) =
        match (hdisplay, vdisplay, refresh_hz) {
            // NVKMS also resolves these two VGA-compatible rasters in its DMT lookup.
            (640, 400, 60) => (25_180, 656, 752, 800, 450, 452, 525, NN),
            (640, 400, 70) => (25_180, 656, 752, 800, 412, 414, 449, PN),
            (640, 400, 85) => (31_500, 672, 736, 832, 401, 404, 445, NP),
            // NVKMS's DMT lookup differs from its established VGA timing.
            (640, 480, 60) => (25_180, 648, 744, 800, 482, 484, 525, NN),
            (640, 480, 72) => (31_500, 656, 696, 832, 481, 484, 520, NN),
            (640, 480, 75) => (31_500, 656, 720, 840, 481, 484, 500, NN),
            (640, 480, 85) => (36_000, 696, 752, 832, 481, 484, 509, NN),
            (800, 600, 60) => (40_000, 840, 968, 1056, 601, 605, 628, PP),
            (800, 600, 72) => (50_000, 856, 976, 1040, 637, 643, 666, PP),
            (800, 600, 75) => (49_500, 816, 896, 1056, 601, 604, 625, PP),
            (800, 600, 85) => (56_250, 832, 896, 1048, 601, 604, 631, PP),
            (1024, 768, 60) => (65_000, 1048, 1184, 1344, 771, 777, 806, NN),
            (1024, 768, 70) => (75_000, 1048, 1184, 1328, 771, 777, 806, NN),
            (1024, 768, 75) => (78_750, 1040, 1136, 1312, 769, 772, 800, PP),
            (1024, 768, 85) => (94_500, 1072, 1168, 1376, 769, 772, 808, PP),
            (1152, 864, 75) => (108_000, 1216, 1344, 1600, 865, 868, 900, PP),
            (1280, 720, 60) => (74_250, 1390, 1430, 1650, 725, 730, 750, PP),
            (1280, 800, 60) => (83_500, 1352, 1480, 1680, 803, 809, 831, NP),
            (1280, 800, 75) => (106_500, 1360, 1488, 1696, 803, 809, 838, NP),
            (1280, 800, 85) => (122_500, 1360, 1496, 1712, 803, 809, 843, NP),
            (1280, 960, 60) => (108_000, 1376, 1488, 1800, 961, 964, 1000, PP),
            (1280, 960, 85) => (148_500, 1344, 1504, 1728, 961, 964, 1011, PP),
            (1280, 1024, 60) => (108_000, 1328, 1440, 1688, 1025, 1028, 1066, PP),
            (1280, 1024, 75) => (135_000, 1296, 1440, 1688, 1025, 1028, 1066, PP),
            (1280, 1024, 85) => (157_500, 1344, 1504, 1728, 1025, 1028, 1072, PP),
            (1400, 1050, 60) => (121_750, 1488, 1632, 1864, 1053, 1057, 1089, NP),
            (1400, 1050, 75) => (156_000, 1504, 1648, 1896, 1053, 1057, 1099, NP),
            (1400, 1050, 85) => (179_500, 1504, 1656, 1912, 1053, 1057, 1105, NP),
            (1440, 900, 60) => (106_500, 1520, 1672, 1904, 903, 909, 934, NP),
            (1440, 900, 75) => (136_750, 1536, 1688, 1936, 903, 909, 942, NP),
            (1440, 900, 85) => (157_000, 1544, 1696, 1952, 903, 909, 948, NP),
            (1600, 900, 60) => (108_000, 1624, 1704, 1800, 901, 904, 1000, PP),
            (1600, 1200, 60) => (162_000, 1664, 1856, 2160, 1201, 1204, 1250, PP),
            (1600, 1200, 65) => (175_500, 1664, 1856, 2160, 1201, 1204, 1250, PP),
            (1600, 1200, 70) => (189_000, 1664, 1856, 2160, 1201, 1204, 1250, PP),
            (1600, 1200, 75) => (202_500, 1664, 1856, 2160, 1201, 1204, 1250, PP),
            (1600, 1200, 85) => (229_500, 1664, 1856, 2160, 1201, 1204, 1250, PP),
            (1680, 1050, 60) => (146_250, 1784, 1960, 2240, 1053, 1059, 1089, NP),
            (1680, 1050, 75) => (187_000, 1800, 1976, 2272, 1053, 1059, 1099, NP),
            (1680, 1050, 85) => (214_750, 1808, 1984, 2288, 1053, 1059, 1105, NP),
            (1792, 1344, 60) => (204_750, 1920, 2120, 2448, 1345, 1348, 1394, NP),
            (1792, 1344, 75) => (261_000, 1888, 2104, 2456, 1345, 1348, 1417, NP),
            (1856, 1392, 60) => (218_250, 1952, 2176, 2528, 1393, 1396, 1439, NP),
            (1856, 1392, 75) => (288_000, 1984, 2208, 2560, 1393, 1396, 1500, NP),
            (1920, 1080, 60) => (148_500, 2008, 2052, 2200, 1084, 1089, 1125, PP),
            (1920, 1200, 60) => (193_250, 2056, 2256, 2592, 1203, 1209, 1245, NP),
            (1920, 1200, 75) => (245_250, 2056, 2264, 2608, 1203, 1209, 1255, NP),
            (1920, 1200, 85) => (281_250, 2064, 2272, 2624, 1203, 1209, 1262, NP),
            (1920, 1440, 60) => (234_000, 2048, 2256, 2600, 1441, 1444, 1500, NP),
            (1920, 1440, 75) => (297_000, 2064, 2288, 2640, 1441, 1444, 1500, NP),
            (2048, 1152, 60) => (162_000, 2074, 2154, 2250, 1153, 1156, 1200, PP),
            (800, 600, 120) => (73_250, 848, 880, 960, 603, 607, 636, PN),
            (1024, 768, 120) => (115_500, 1072, 1104, 1184, 771, 775, 813, PN),
            (1280, 800, 120) => (146_250, 1328, 1360, 1440, 803, 809, 847, PN),
            (1280, 960, 120) => (175_500, 1328, 1360, 1440, 963, 967, 1017, PN),
            (1280, 1024, 120) => (187_250, 1328, 1360, 1440, 1027, 1034, 1084, PN),
            // Both stock tables return vTotal == vVisible for DMT 2Dh.
            // The common raster validation below rejects it.
            (1400, 1050, 120) => (208_000, 1448, 1480, 1560, 1053, 1057, 1050, PN),
            (1440, 900, 120) => (182_750, 1488, 1520, 1600, 903, 909, 953, PN),
            (1600, 1200, 120) => (268_250, 1648, 1680, 1760, 1203, 1207, 1271, PN),
            (1680, 1050, 120) => (245_500, 1728, 1760, 1840, 1053, 1059, 1112, PN),
            (1792, 1344, 120) => (333_250, 1840, 1872, 1952, 1347, 1351, 1423, PN),
            (1856, 1392, 120) => (356_500, 1904, 1936, 2016, 1395, 1399, 1474, PN),
            (1920, 1200, 120) => (317_000, 1968, 2000, 2080, 1203, 1209, 1271, PN),
            (1920, 1440, 120) => (380_500, 1968, 2000, 2080, 1443, 1447, 1525, PN),
            _ => return None,
        };
    Some(edid_raster(
        pclk_khz,
        [hdisplay, hsync_start, hsync_end, htotal],
        [vdisplay, vsync_start, vsync_end, vtotal],
        flags,
    ))
}

// Progressive GTF and CVT normal blanking for EDID's eight-pixel cells.
// Both reserve 550 us for vertical sync and back porch and center horizontal
// sync at the midpoint of blanking. Their rounding and clock steps differ.
fn formula_standard_timing(
    width: u32,
    height: u32,
    refresh_hz: u32,
    use_cvt: bool,
) -> Option<NvkmsModeTiming> {
    let (w, h, rate) = (u64::from(width), u64::from(height), u64::from(refresh_hz));
    // Time left in one second after reserving 550 us for each frame.
    let available_us = 1_000_000 - 550 * rate;
    let front = if use_cvt { 3 } else { 1 };
    let active_lines_per_second = (h + front) * rate;
    let sync_back_numerator = 550 * active_lines_per_second;
    let nearest = |n: u64, d: u64| (n + d / 2) / d;

    let (htotal, hsync, vtotal, vsync, clock) = if use_cvt {
        // CVT's sync width depends on the resulting aspect ratio. Only
        // 1280x1024 uses the seven-line pulse among EDID standard codes.
        let vsync = if w * 3 == h * 4 {
            4
        } else if w * 9 == h * 16 {
            5
        } else if w * 5 == h * 8 {
            6
        } else if (width, height) == (1280, 1024) {
            7
        } else {
            10
        };
        let vtotal = h + front + (sync_back_numerator / available_us + 1).max(vsync + 6);
        // Duty cycle is at least 20%. Keep it as a ratio to preserve the
        // 16-pixel blanking granularity and the 250 kHz clock step.
        let duty = (30 * active_lines_per_second)
            .saturating_sub(3 * available_us / 10)
            .max(20 * active_lines_per_second);
        let blank = 16 * (w * duty / (16 * (100 * active_lines_per_second - duty)));
        let total = w + blank;
        let clock = 250 * (4 * total * active_lines_per_second / available_us);
        (total, 8 * (total / 100), vtotal, vsync, clock)
    } else {
        let vtotal = h + front + nearest(sync_back_numerator, available_us);
        let line_hz = rate * vtotal;
        // GTF uses the final line frequency for its blanking duty cycle.
        let duty = (30 * line_hz).checked_sub(300_000)?;
        let blank = 16 * nearest(w * duty, 16 * (100 * line_hz - duty));
        let total = w + blank;
        let clock = 10 * nearest(total * line_hz, 10_000);
        (total, 8 * nearest(total, 100), vtotal, 3, clock)
    };
    let hsync_end = (w + htotal) / 2;
    Some(edid_raster(
        clock as u32,
        [
            width,
            (hsync_end - hsync) as u32,
            hsync_end as u32,
            htotal as u32,
        ],
        [
            height,
            (h + front) as u32,
            (h + front + vsync) as u32,
            vtotal as u32,
        ],
        MODE_FLAG_NHSYNC | MODE_FLAG_PVSYNC,
    ))
}

// Stock tries DMT first, then CVT for EDID 1.4 or GTF for older revisions.
fn synthesize_standard_timing(
    hdisplay: u32,
    vdisplay: u32,
    refresh_hz: u32,
    use_cvt: bool,
    w_mm: u32,
    h_mm: u32,
) -> Option<NvkmsModeTiming> {
    if hdisplay < 320 || vdisplay < 200 || !(24..=240).contains(&refresh_hz) {
        return None;
    }
    let mut timing = standard_dmt(hdisplay, vdisplay, refresh_hz)
        .or_else(|| formula_standard_timing(hdisplay, vdisplay, refresh_hz, use_cvt))?;
    timing.width_mm = w_mm;
    timing.height_mm = h_mm;
    if validate_mode_timing(
        &timing,
        MAX_DISPLAY_WIDTH,
        MAX_DISPLAY_HEIGHT,
        MAX_PIXEL_CLOCK_KHZ,
    )
    .is_ok()
    {
        Some(timing)
    } else {
        None
    }
}

/// The CTA-861-G timing for `vic` when it fits the limits the other EDID timing sources are
/// held to. A code whose mode `NVKMS_IOCTL_VALIDATE_MODE_INDEX` can never accept is not
/// offered, so an EDID holding only such codes still gets the fallback list.
fn cta_vic_timing(vic: u8, w_mm: u32, h_mm: u32) -> Option<NvkmsModeTiming> {
    let timing = cta_vic_table(vic, w_mm, h_mm)?;
    validate_mode_timing(
        &timing,
        MAX_DISPLAY_WIDTH,
        MAX_DISPLAY_HEIGHT,
        MAX_PIXEL_CLOCK_KHZ,
    )
    .ok()?;
    Some(timing)
}

/// Exact CTA-861-G Short Video Descriptor (VIC `1..=127`, `193..=219`) timing table
/// matching stock 580.178.04 / 620.85.02 `EIA861B[]` + `RRx1kToPclk` + `NVT_TIMINGtoNvModeTimings`.
fn cta_vic_table(vic: u8, w_mm: u32, h_mm: u32) -> Option<NvkmsModeTiming> {
    const POS: u32 = MODE_FLAG_PHSYNC | MODE_FLAG_PVSYNC;
    const NEG: u32 = MODE_FLAG_NHSYNC | MODE_FLAG_NVSYNC;
    const NEG_I: u32 = NEG | MODE_FLAG_INTERLACE;
    const POS_I: u32 = POS | MODE_FLAG_INTERLACE;

    // CTA-861 Tables 1 and 2. Wider 480p and 576p formats multiply every
    // horizontal interval. The high refresh variants change only the rate.
    let progressive_480 = |refresh_mhz, scale: u32| {
        (
            refresh_mhz,
            720 * scale,
            736 * scale,
            798 * scale,
            858 * scale,
            480,
            489,
            495,
            525,
            NEG,
        )
    };
    let sd_480 = |refresh_mhz, scale: u32, interlaced: bool, vfp: u32| {
        let v_scale = if interlaced { 2 } else { 1 };
        let vd = 240 * v_scale;
        let vss = (240 + vfp) * v_scale;
        let vt = if interlaced { 524 } else { 263 };
        (
            refresh_mhz,
            1440 * scale,
            1478 * scale,
            1602 * scale,
            1716 * scale,
            vd,
            vss,
            vss + 3 * v_scale,
            vt,
            if interlaced { NEG_I } else { NEG },
        )
    };
    let progressive_576 = |refresh_mhz, scale: u32| {
        // The stock 580/620 EIA861B table reports positive VSync only for VICs 29 and 30.
        let vpol = if scale == 2 {
            MODE_FLAG_PVSYNC
        } else {
            MODE_FLAG_NVSYNC
        };
        (
            refresh_mhz,
            720 * scale,
            732 * scale,
            796 * scale,
            864 * scale,
            576,
            581,
            586,
            625,
            MODE_FLAG_NHSYNC | vpol,
        )
    };
    let sd_576 = |refresh_mhz, scale: u32, interlaced: bool| {
        let v_scale = if interlaced { 2 } else { 1 };
        (
            refresh_mhz,
            1440 * scale,
            1464 * scale,
            1590 * scale,
            1728 * scale,
            288 * v_scale,
            290 * v_scale,
            293 * v_scale,
            312 * v_scale,
            if interlaced { NEG_I } else { NEG },
        )
    };
    let progressive_720 = |refresh_mhz, width, hfp, total, vtotal, flags| {
        let sync_start = width + hfp;
        (
            refresh_mhz,
            width,
            sync_start,
            sync_start + 40,
            total,
            720,
            725,
            730,
            vtotal,
            flags,
        )
    };
    // CTA-861 1080i formats with alternating half-lines share the field raster.
    let interlaced_1080 = |refresh_mhz, sync_start, total| {
        (
            refresh_mhz,
            1920,
            sync_start,
            sync_start + 44,
            total,
            1080,
            1084,
            1094,
            1124,
            POS_I,
        )
    };
    let progressive_1080 = |refresh_mhz, width, hfp, total, vtotal| {
        let sync_start = width + hfp;
        (
            refresh_mhz,
            width,
            sync_start,
            sync_start + 44,
            total,
            1080,
            1084,
            1089,
            vtotal,
            POS,
        )
    };
    // CTA-861-G tables 1 and 2: all 2160p formats share an 88-pixel HSync pulse,
    // VSync at lines 2168..2178, and positive sync polarity.
    let progressive_2160 = |refresh_mhz, width, hfp, total, vtotal| {
        let sync_start = width + hfp;
        (
            refresh_mhz,
            width,
            sync_start,
            sync_start + 88,
            total,
            2160,
            2168,
            2178,
            vtotal,
            POS,
        )
    };
    let progressive_4320 = |refresh_mhz, width, hfp, total, vtotal| {
        let sync_start = width + hfp;
        (
            refresh_mhz,
            width,
            sync_start,
            sync_start + 176,
            total,
            4320,
            4336,
            4356,
            vtotal,
            POS,
        )
    };
    // (refresh_mhz, hdisp, hss, hse, htot, vdisp, vss, vse, vtot, flags)
    let (refresh_mhz, hd, hss, hse, ht, vd, vss, vse, vt, flags) = match vic {
        1 => (59_940, 640, 656, 752, 800, 480, 490, 492, 525, NEG),
        2 | 3 => progressive_480(59_940, 1),
        4 | 69 => progressive_720(59_940, 1280, 110, 1650, 750, POS),
        5 => interlaced_1080(59_940, 2008, 2200),
        6 | 7 => sd_480(59_940, 1, true, 4),
        8 | 9 => sd_480(59_940, 1, false, 4),
        10 | 11 => sd_480(59_940, 2, true, 4),
        12 | 13 => sd_480(59_940, 2, false, 5),
        14 | 15 => progressive_480(59_940, 2),
        16 | 76 => progressive_1080(59_940, 1920, 88, 2200, 1125),
        17 | 18 => progressive_576(50_000, 1),
        19 | 68 => progressive_720(50_000, 1280, 440, 1980, 750, POS),
        20 => interlaced_1080(50_000, 2448, 2640),
        21 | 22 => sd_576(50_000, 1, true),
        23 | 24 => sd_576(50_000, 1, false),
        25 | 26 => sd_576(50_000, 2, true),
        27 | 28 => sd_576(50_000, 2, false),
        29 | 30 => progressive_576(50_000, 2),
        31 | 75 => progressive_1080(50_000, 1920, 528, 2640, 1125),
        32 | 72 => progressive_1080(23_976, 1920, 638, 2750, 1125),
        33 | 73 => progressive_1080(25_000, 1920, 528, 2640, 1125),
        34 | 74 => progressive_1080(29_970, 1920, 88, 2200, 1125),
        35 | 36 => progressive_480(59_940, 4),
        37 | 38 => progressive_576(50_000, 4),
        // VIC 39 uses two equal 625-line fields and negative vertical sync.
        39 => (
            50_000,
            1920,
            1952,
            2120,
            2304,
            1080,
            1126,
            1136,
            1250,
            MODE_FLAG_PHSYNC | MODE_FLAG_NVSYNC | MODE_FLAG_INTERLACE,
        ),
        40 => interlaced_1080(100_000, 2448, 2640),
        41 | 70 => progressive_720(100_000, 1280, 440, 1980, 750, POS),
        42 | 43 => progressive_576(100_000, 1),
        44 | 45 => sd_576(100_000, 1, true),
        46 => interlaced_1080(119_880, 2008, 2200),
        47 | 71 => progressive_720(119_880, 1280, 110, 1650, 750, POS),
        48 | 49 => progressive_480(119_880, 1),
        50 | 51 => sd_480(119_880, 1, true, 4),
        52 | 53 => progressive_576(200_000, 1),
        54 | 55 => sd_576(200_000, 1, true),
        56 | 57 => progressive_480(239_760, 1),
        58 | 59 => sd_480(239_760, 1, true, 4),
        60 | 65 => progressive_720(23_976, 1280, 1760, 3300, 750, POS),
        61 | 66 => progressive_720(25_000, 1280, 2420, 3960, 750, POS),
        // Stock 580/620 EIA861B encodes negative HSync on VIC 62 and positive on VIC 67.
        62 => progressive_720(
            29_970,
            1280,
            1760,
            3300,
            750,
            MODE_FLAG_NHSYNC | MODE_FLAG_PVSYNC,
        ),
        63 | 78 => progressive_1080(119_880, 1920, 88, 2200, 1125),
        64 | 77 => progressive_1080(100_000, 1920, 528, 2640, 1125),
        67 => progressive_720(29_970, 1280, 1760, 3300, 750, POS),
        79 => progressive_720(23_976, 1680, 1360, 3300, 750, POS),
        80 => progressive_720(25_000, 1680, 1228, 3168, 750, POS),
        81 => progressive_720(29_970, 1680, 700, 2640, 750, POS),
        82 => progressive_720(50_000, 1680, 260, 2200, 750, POS),
        83 => progressive_720(59_940, 1680, 260, 2200, 750, POS),
        84 => progressive_720(100_000, 1680, 60, 2000, 825, POS),
        85 => progressive_720(119_880, 1680, 60, 2000, 825, POS),
        86 => progressive_1080(23_976, 2560, 998, 3750, 1100),
        87 => progressive_1080(25_000, 2560, 448, 3200, 1125),
        88 => progressive_1080(29_970, 2560, 768, 3520, 1125),
        89 => progressive_1080(50_000, 2560, 548, 3300, 1125),
        90 => progressive_1080(59_940, 2560, 248, 3000, 1100),
        91 => progressive_1080(100_000, 2560, 218, 2970, 1250),
        92 => progressive_1080(119_880, 2560, 548, 3300, 1250),
        93 | 103 => progressive_2160(23_976, 3840, 1276, 5500, 2250),
        94 | 104 => progressive_2160(25_000, 3840, 1056, 5280, 2250),
        95 | 105 => progressive_2160(29_970, 3840, 176, 4400, 2250),
        96 | 106 => progressive_2160(50_000, 3840, 1056, 5280, 2250),
        97 | 107 => progressive_2160(59_940, 3840, 176, 4400, 2250),
        98 => progressive_2160(23_976, 4096, 1020, 5500, 2250),
        99 => progressive_2160(25_000, 4096, 968, 5280, 2250),
        100 => progressive_2160(29_970, 4096, 88, 4400, 2250),
        101 => progressive_2160(50_000, 4096, 968, 5280, 2250),
        102 => progressive_2160(59_940, 4096, 88, 4400, 2250),
        108 | 109 => progressive_720(47_950, 1280, 960, 2500, 750, POS),
        110 => progressive_720(47_950, 1680, 810, 2750, 750, POS),
        111 | 112 => progressive_1080(47_950, 1920, 638, 2750, 1125),
        113 => progressive_1080(47_950, 2560, 998, 3750, 1100),
        114 | 116 => progressive_2160(47_950, 3840, 1276, 5500, 2250),
        115 => progressive_2160(47_950, 4096, 1020, 5500, 2250),
        117 | 119 => progressive_2160(100_000, 3840, 1056, 5280, 2250),
        118 | 120 => progressive_2160(119_880, 3840, 176, 4400, 2250),
        121 => progressive_2160(23_976, 5120, 1996, 7500, 2200),
        122 => progressive_2160(25_000, 5120, 1696, 7200, 2200),
        123 => progressive_2160(29_970, 5120, 664, 6000, 2200),
        124 => progressive_2160(47_950, 5120, 746, 6250, 2475),
        125 => progressive_2160(50_000, 5120, 1096, 6600, 2250),
        126 => progressive_2160(59_940, 5120, 164, 5500, 2250),
        127 => progressive_2160(100_000, 5120, 1096, 6600, 2250),
        // Stock 580/620 EIA861B uses exact 120.000 Hz (not 119.880 Hz) for VIC 193.
        193 => progressive_2160(120_000, 5120, 164, 5500, 2250),
        194 | 202 => progressive_4320(23_976, 7680, 2552, 11_000, 4500),
        195 | 203 => progressive_4320(25_000, 7680, 2352, 10_800, 4400),
        196 | 204 => progressive_4320(29_970, 7680, 552, 9000, 4400),
        197 | 205 => progressive_4320(47_950, 7680, 2552, 11_000, 4500),
        198 | 206 => progressive_4320(50_000, 7680, 2352, 10_800, 4400),
        199 | 207 => progressive_4320(59_940, 7680, 552, 9000, 4400),
        200 | 208 => progressive_4320(100_000, 7680, 2112, 10_560, 4500),
        201 | 209 => progressive_4320(119_880, 7680, 352, 8800, 4500),
        210 => progressive_4320(23_976, 10_240, 1492, 12_500, 4950),
        211 => progressive_4320(25_000, 10_240, 2492, 13_500, 4400),
        212 => progressive_4320(29_970, 10_240, 288, 11_000, 4500),
        213 => progressive_4320(47_950, 10_240, 1492, 12_500, 4950),
        214 => progressive_4320(50_000, 10_240, 2492, 13_500, 4400),
        215 => progressive_4320(59_940, 10_240, 288, 11_000, 4500),
        216 => progressive_4320(100_000, 10_240, 2192, 13_200, 4500),
        217 => progressive_4320(119_880, 10_240, 288, 11_000, 4500),
        218 => progressive_2160(100_000, 4096, 800, 5280, 2250),
        219 => progressive_2160(119_880, 4096, 88, 4400, 2250),
        _ => return None,
    };
    // For interlaced SVDs the stock converter reports twice the integer field
    // total. Its clock calculation includes one extra line across both fields,
    // including for VIC 39. The reply retains the table's field rate.
    let interlaced = flags & MODE_FLAG_INTERLACE != 0;
    let fields = if interlaced { 2u64 } else { 1u64 };
    let frame_pixels = u64::from(ht) * u64::from(vt + u32::from(interlaced));
    let divisor = 10_000_000 * fields;
    let clock_10khz = (frame_pixels * u64::from(refresh_mhz) + divisor / 2) / divisor;
    Some(NvkmsModeTiming {
        pixel_clock_khz: (clock_10khz * 10) as u32,
        hdisplay: hd,
        hsync_start: hss,
        hsync_end: hse,
        htotal: ht,
        vdisplay: vd,
        vsync_start: vss,
        vsync_end: vse,
        vtotal: vt,
        flags,
        width_mm: w_mm,
        height_mm: h_mm,
        image_size_mm: [0; 2],
        refresh_mhz,
        preferred: 0,
        source: MODE_SOURCE_EDID,
        pad: [0; 2],
    })
}

// HDMI 1.4b VSDB extended video codes 1..=4 share these CTA rasters.
// HDMI VIC 4 uses the integer 24 Hz clock for the same raster as CTA VIC 98.
const HDMI_TO_CTA: [u8; 4] = [95, 94, 93, 98];

fn record_hdmi_vics(payload: &[u8], order: &mut [u8; HDMI_TO_CTA.len()]) {
    // HDMI Licensing OUI, physical address, capabilities, TMDS clock and flags.
    let [0x03, 0x0c, 0x00, _, _, _, _, flags, rest @ ..] = payload else {
        return;
    };
    if flags & 0x20 == 0 {
        return;
    }
    // Interlaced latency fields can only follow the progressive pair.
    let latency_bytes = match flags & 0xc0 {
        0xc0 => 4,
        0x80 => 2,
        _ => 0,
    };
    let Some([_, lengths, data @ ..]) = rest.get(latency_bytes..) else {
        return;
    };
    // HDMI_VIC_LEN occupies the top three bits. Ignore any following 3D data.
    let Some(codes) = data.get(..usize::from(lengths >> 5)) else {
        return;
    };
    for &code in codes {
        let Some(&vic) = HDMI_TO_CTA.get(usize::from(code.wrapping_sub(1))) else {
            continue;
        };
        // 580.178.04 _nv003348kms moves each HDMI timing to the front.
        // Keep only its first occurrence in that reversed order.
        let mut next = vic;
        for slot in order.iter_mut() {
            core::mem::swap(slot, &mut next);
            if next == vic || next == 0 {
                break;
            }
        }
    }
}

/// Fingerprint the raster and the reported rate used by NVKMS vertical range validation.
fn mode_timing_hash(m: &NvkmsModeTiming) -> u64 {
    let fields = [
        m.pixel_clock_khz,
        m.hdisplay,
        m.hsync_start,
        m.hsync_end,
        m.htotal,
        m.vdisplay,
        m.vsync_start,
        m.vsync_end,
        m.vtotal,
        m.flags,
    ];
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    let mut i = 0;
    while i < fields.len() {
        let bytes = fields[i].to_le_bytes();
        let mut b = 0;
        while b < 4 {
            h ^= bytes[b] as u64;
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
            b += 1;
        }
        i += 1;
    }
    // A fixed raster can have distinct reported rates after pixel-clock rounding.
    h ^ u64::from(m.refresh_mhz)
}

const MODE_BATCH: usize = 48;
// A base descriptor contains one DTD or up to six standard timings. Each
// extension holds at most six detailed timings. visit() offers each one-byte
// CTA VIC at most once, plus four HDMI codes per retained CTA extension.
const BASE_OFFERS: usize = 4 * 6 + 8 + ESTABLISHED_DMT.len();
const MAX_VIDEO_CODES: usize = 256 + 2 * HDMI_TO_CTA.len();
const MAX_OFFERS: usize = BASE_OFFERS + 6 * u8::MAX as usize + MAX_VIDEO_CODES;

fn batch_contains(keys: &[u64], clocks: &[u32], key: u64, clock: u32) -> bool {
    // The original selector cached fingerprints for the first 48 modes and
    // compared both the clock and the fingerprint for subsequent modes.
    if clocks.is_empty() {
        return keys.contains(&key);
    }
    keys.iter()
        .zip(clocks)
        .any(|(&previous, &pixel_clock)| previous == key && pixel_clock == clock)
}

/// DisplayID Type I and Type VII share the 20-byte raster layout. Type I
/// clocks count 10 kHz units and Type VII clocks count 1 kHz units.
fn displayid_detailed_timing(
    d: &[u8; 20],
    clock_unit: u32,
    revision: u8,
    w_mm: u32,
    h_mm: u32,
) -> Option<NvkmsModeTiming> {
    // This path exposes ordinary progressive, non-stereo timings.
    if d[3] & 0x70 != 0 {
        return None;
    }
    let word = |lo, hi| u32::from(u16::from_le_bytes([lo, hi])) + 1;
    let clock = (u32::from_le_bytes([d[0], d[1], d[2], 0]) + 1) * clock_unit;
    let hdisplay = word(d[4], d[5]);
    let htotal = hdisplay + word(d[6], d[7]);
    let hsync_start = hdisplay + word(d[8], d[9] & 0x7f);
    let vdisplay = word(d[12], d[13]);
    let vtotal = vdisplay + word(d[14], d[15]);
    let vsync_start = vdisplay + word(d[16], d[17] & 0x7f);
    let hpol = if d[9] & 0x80 != 0 {
        MODE_FLAG_PHSYNC
    } else {
        MODE_FLAG_NHSYNC
    };
    let vpol = if d[17] & 0x80 != 0 {
        MODE_FLAG_PVSYNC
    } else {
        MODE_FLAG_NVSYNC
    };
    let timing = NvkmsModeTiming {
        pixel_clock_khz: clock,
        hdisplay,
        hsync_start,
        hsync_end: hsync_start + word(d[10], d[11]),
        htotal,
        vdisplay,
        vsync_start,
        vsync_end: vsync_start + word(d[18], d[19]),
        vtotal,
        flags: hpol | vpol,
        width_mm: w_mm,
        height_mm: h_mm,
        image_size_mm: [0; 2],
        refresh_mhz: compute_refresh_mhz(clock, htotal, vtotal),
        // Type VII revision 2 reuses bit 7 for YCbCr 4:2:0 support.
        preferred: u8::from(revision < 2 && d[3] & 0x80 != 0),
        source: MODE_SOURCE_EDID,
        pad: [0; 2],
    };
    validate_mode_timing(
        &timing,
        MAX_DISPLAY_WIDTH,
        MAX_DISPLAY_HEIGHT,
        MAX_PIXEL_CLOCK_KHZ,
    )
    .ok()?;
    Some(timing)
}

fn offer_displayid_modes(
    blk: &[u8],
    w_mm: u32,
    h_mm: u32,
    offer: &mut impl FnMut(NvkmsModeTiming) -> bool,
) -> bool {
    let end = 5 + usize::from(blk[2]);
    if end >= 127 || blk[1..=end].iter().fold(0u8, |a, b| a.wrapping_add(*b)) != 0 {
        return false;
    }
    let mut payload = &blk[5..end];
    while let [tag, revision, len, rest @ ..] = payload {
        let Some((data, next)) = rest.split_at_checked(usize::from(*len)) else {
            break;
        };
        payload = next;
        let clock_unit = match (blk[1] >> 4, tag) {
            (1, 0x03) => 10,
            // Handle the original 20-byte Type VII descriptor format.
            (2, 0x22) if revision & 0x70 == 0 => 1,
            _ => continue,
        };
        let (timings, remainder) = data.as_chunks::<20>();
        if !remainder.is_empty() {
            continue;
        }
        for d in timings {
            if let Some(m) = displayid_detailed_timing(d, clock_unit, revision & 7, w_mm, h_mm)
                && offer(m)
            {
                return true;
            }
        }
    }
    false
}

/// Enumerates EDID modes (base DTDs, CTA and DisplayID extension timings, Standard Timings,
/// Established Timings, HDMI vendor timings, and VESA fallback) and writes mode `mode_index` into `out`.
///
/// Returns:
/// - `0` when `mode_index` is valid and written into `out`
/// - `1` when `mode_index >= total_modes` (`end = true` in `NVKMS_IOCTL_VALIDATE_MODE_INDEX`)
pub fn validate_mode_index_from_edid(
    edid: &[u8],
    mode_index: u32,
    out: &mut NvkmsModeTiming,
) -> i32 {
    // The fallback list is fixed and its five timings are distinct.
    fn fallback(index: u32, out: &mut NvkmsModeTiming) -> i32 {
        if let Some(mode) = FALLBACK_MODES.get(index as usize) {
            *out = *mode;
            0
        } else {
            1
        }
    }
    if !edid_base_block_valid(edid) {
        return fallback(mode_index, out);
    }
    let (blocks, _) = edid.as_chunks::<128>();
    let ext_blocks = usize::from(edid[126]).min(blocks.len() - 1);
    let timings = EdidTimings {
        base: &blocks[0],
        extensions: &blocks[1..1 + ext_blocks],
    };
    if mode_index >= BASE_MODE_SLOTS && mode_index >= timings.upper_bound() {
        return 1;
    }
    // A target in the first batch can never require a second pass.
    let count = if mode_index < MODE_BATCH as u32 {
        timings.select::<MODE_BATCH, 0>(mode_index, out, &mut [], &mut [])
    } else {
        let mut duplicates = [core::hint::black_box(0u64); MAX_OFFERS.div_ceil(64)];
        let mut clocks = [core::hint::black_box(0u32); MODE_BATCH];
        timings.select::<MODE_BATCH, _>(mode_index, out, &mut duplicates, &mut clocks)
    };
    if count == 0 {
        return fallback(mode_index, out);
    }
    i32::from(mode_index >= count)
}

// Four base DTDs, eight standard timings and the supported established timings.
const BASE_MODE_SLOTS: u32 = 4 + 8 + ESTABLISHED_DMT.len() as u32;

struct EdidTimings<'a> {
    base: &'a [u8; 128],
    extensions: &'a [[u8; 128]],
}

impl EdidTimings<'_> {
    // E-EDID 1.1 and later can use a base descriptor for six additional
    // standard timings in place of one DTD (tag FAh, E-EDID section 3.10.3).
    fn additional_standard_descriptors(&self) -> impl Iterator<Item = &[u8; 18]> {
        self.base[54..126]
            .as_chunks::<18>()
            .0
            .iter()
            .filter(|d| self.base[18] == 1 && self.base[19] >= 1 && d[..5] == [0, 0, 0, 0xfa, 0])
    }

    fn upper_bound(&self) -> u32 {
        // Each additional descriptor occupies a DTD slot and can supply six modes.
        let mut upper = BASE_MODE_SLOTS + 5 * self.additional_standard_descriptors().count() as u32;
        let mut video_bytes = 0;
        for blk in self.extensions {
            if blk[0] == 0x02 {
                let start = u32::from(blk[2]).min(127);
                if start >= 4 {
                    // Counting headers and invalid video codes can only overestimate.
                    video_bytes += start - 4;
                    upper += (127 - start) / 18;
                }
            } else if blk[0] == 0x70 {
                upper += (u32::from(blk[2]) / 20).min(6);
            }
        }
        upper + video_bytes.min(MAX_VIDEO_CODES as u32)
    }

    // Each pass consumes 48 distinct timings or finishes the lookup. Mark
    // later occurrences of that batch by ordinal so subsequent passes can
    // skip them. At the kernel entry (2,048 bytes, 15 extensions), at most
    // BASE_OFFERS + 15 * 6 + 264 = 398 candidates need at most nine passes.
    // This also bounds end-of-list lookups and candidates later rejected by KMS.
    #[inline(never)]
    fn select<const BATCH: usize, const WORDS: usize>(
        &self,
        target: u32,
        out: &mut NvkmsModeTiming,
        duplicates: &mut [u64; WORDS],
        clocks: &mut [u32],
    ) -> u32 {
        // Only the occupied prefix is read. An opaque fill avoids a kernel memset.
        let mut keys = [core::hint::black_box(0u64); BATCH];
        let mut count = 0;
        let mut start = 0;
        loop {
            let mut used = 0;
            let mut ordinal = 0;
            let mut next = None;
            if self.visit(|mode| {
                let i = ordinal;
                ordinal += 1;
                let bit = 1u64 << (i % 64);
                if i < start || (WORDS != 0 && duplicates[i / 64] & bit != 0) {
                    return false;
                }
                let key = mode_timing_hash(&mode);
                let previous_clocks = if WORDS == 0 || start == 0 {
                    &[]
                } else {
                    &clocks[..used]
                };
                if batch_contains(&keys[..used], previous_clocks, key, mode.pixel_clock_khz) {
                    if WORDS != 0 {
                        duplicates[i / 64] |= bit;
                    }
                    return false;
                }
                if WORDS != 0 && used == BATCH {
                    next.get_or_insert(i);
                    return false;
                }
                keys[used] = key;
                if WORDS != 0 && start != 0 {
                    clocks[used] = mode.pixel_clock_khz;
                }
                used += 1;
                count += 1;
                if count - 1 == target {
                    *out = mode;
                    return true;
                }
                false
            }) {
                return count;
            }
            let Some(first_remaining) = next else {
                return count;
            };
            start = first_remaining;
        }
    }

    // Visit detailed and standard timings in source order. A repeated short
    // video code always decodes to the same timing for this monitor.
    // Keep the extension parser's scratch space out of select's 48-entry key array frame.
    #[inline(never)]
    fn visit(&self, mut emit: impl FnMut(NvkmsModeTiming) -> bool) -> bool {
        #[cfg(test)]
        tests::TIMING_VISITS.set(tests::TIMING_VISITS.get() + 1);
        let mut ordinary = false;
        let mut offer = |mut mode: NvkmsModeTiming| {
            ordinary = true;
            // Established timings may reuse a VESA raster from FALLBACK_MODES.
            mode.source = MODE_SOURCE_EDID;
            emit(mode)
        };
        let edid = self.base;
        // E-EDID 1.4 Table 3.12: a single nonzero byte encodes an aspect ratio.
        let (w_mm, h_mm) = match (edid[21], edid[22]) {
            (0, _) | (_, 0) => (0, 0),
            (w, h) => (u32::from(w) * 10, u32::from(h) * 10),
        };

        // 1. Base-block Detailed Timing Descriptors (4 slots at bytes 54..126).
        // Before EDID 1.4, feature byte bit 1 marked the first DTD as preferred.
        // In 1.4 the first DTD is preferred and the bit describes its native format.
        let preferred_dtd = edid[19] >= 4 || edid[24] & 0x02 != 0;
        let mut slot = 0usize;
        while slot < 4 {
            let off = 54 + slot * 18;
            if let Some(m) = parse_dtd(&edid[off..off + 18], w_mm, h_mm, slot == 0 && preferred_dtd)
            {
                if offer(m) {
                    return true;
                }
            }
            slot += 1;
        }

        // 2. CTA or DisplayID timings in extension order.
        let mut seen_vics = [0u64; 4];
        // 580.178.04 _nv000681kms and _nv002498kms retain the first and
        // last CTA collections, each with up to four vendor-specific blocks.
        let mut hdmi = [[0; HDMI_TO_CTA.len()]; 2];
        let mut hdmi_slot = 0;
        for blk in self.extensions {
            let mut sum: u8 = 0;
            let mut b = 0;
            while b < 128 {
                sum = sum.wrapping_add(blk[b]);
                b += 1;
            }
            if sum == 0 && blk[0] == 0x70 && offer_displayid_modes(blk, w_mm, h_mm, &mut offer) {
                return true;
            }
            if sum == 0 && blk[0] == 0x02 {
                let order = &mut hdmi[hdmi_slot];
                *order = [0; HDMI_TO_CTA.len()];
                hdmi_slot = 1;
                let mut vendors = 0;
                let dtd_start = (blk[2] as usize).min(127);
                // 2a. CTA-861 Data Block Collection (bytes 4..dtd_start): decode Video Data
                // Blocks (tag 2) Short Video Descriptors (VICs) for VIC-only modes (e.g. 4K60).
                let mut pos = 4usize;
                // 580.178.04 _nv002493kms enters the data-block decoder
                // only for CTA revision >= 3. Older revisions retain DTDs.
                while blk[1] >= 3 && pos < dtd_start {
                    let hdr = blk[pos];
                    let tag = (hdr >> 5) & 0x7;
                    let len = (hdr & 0x1f) as usize;
                    pos += 1;
                    let end = pos.saturating_add(len).min(dtd_start);
                    if tag == 2 {
                        let mut j = pos;
                        while j < end {
                            let svd = blk[j];
                            // CTA-861-G: 1..=64 mask bit 7 (native flag); 129..=192 also mask bit 7.
                            let vic = if (svd & 0x7f) <= 64 { svd & 0x7f } else { svd };
                            let word = &mut seen_vics[usize::from(vic / 64)];
                            let bit = 1u64 << (vic % 64);
                            if *word & bit == 0 {
                                *word |= bit;
                                if let Some(m) = cta_vic_timing(vic, w_mm, h_mm)
                                    && offer(m)
                                {
                                    return true;
                                }
                            }
                            j += 1;
                        }
                    } else if tag == 3 && vendors < 4 {
                        if len < 3 {
                            // A vendor block without an OUI invalidates the collection.
                            *order = [0; HDMI_TO_CTA.len()];
                            vendors = 4;
                        } else if end - pos == len {
                            vendors += 1;
                            record_hdmi_vics(&blk[pos..end], order);
                        }
                    }
                    pos = end;
                }
                // 2b. CTA-861 extension DTDs (bytes dtd_start..127).
                let mut dtd_off = dtd_start;
                while dtd_off >= 4 && dtd_off + 18 <= 127 {
                    if let Some(m) = parse_dtd(&blk[dtd_off..dtd_off + 18], w_mm, h_mm, false) {
                        if offer(m) {
                            return true;
                        }
                    }
                    dtd_off += 18;
                }
            }
        }

        // 3. Base Standard Timings followed by additional Standard Timing descriptors.
        for pair in edid[38..54].as_chunks::<2>().0.iter().chain(
            self.additional_standard_descriptors()
                .flat_map(|d| d[5..17].as_chunks::<2>().0.iter()),
        ) {
            let b0 = pair[0];
            let b1 = pair[1];
            if !(b0 == 0x01 && b1 == 0x01) && b0 != 0x00 {
                let h = ((b0 as u32) + 31) * 8;
                let v = match (b1 >> 6) & 0x3 {
                    // VESA E-EDID Table 3.19: code 00 meant 1:1 before EDID 1.3.
                    0 if edid[18] == 1 && edid[19] < 3 => h,
                    0 => (h * 10) / 16,
                    1 => (h * 3) / 4,
                    2 => (h * 4) / 5,
                    _ => (h * 9) / 16,
                };
                let refresh = ((b1 & 0x3f) as u32) + 60;
                if let Some(m) =
                    synthesize_standard_timing(h, v, refresh, edid[19] >= 4, w_mm, h_mm)
                {
                    if offer(m) {
                        return true;
                    }
                }
            }
        }

        // 4. DMT-backed Established Timings I and II.
        let established = u16::from_be_bytes([edid[35], edid[36]]);
        for &(mask, mut mode) in &ESTABLISHED_DMT {
            if established & mask != 0 {
                // In EDID 1.4 a zero size byte can encode an aspect ratio.
                (mode.width_mm, mode.height_mm) = if w_mm != 0 && h_mm != 0 {
                    (w_mm, h_mm)
                } else {
                    (0, 0)
                };
                if offer(mode) {
                    return true;
                }
            }
        }

        // 5. Append HDMI vendor timings in stock priority order within the
        // list. Keep existing indices and preferred DTDs on duplicate rasters.
        for &vic in hdmi.iter().rev().flatten() {
            if vic != 0
                && let Some(mut mode) = cta_vic_timing(vic, w_mm, h_mm)
            {
                if vic == 98 {
                    mode.pixel_clock_khz = 297_000;
                    mode.refresh_mhz = 24_000;
                }
                if emit(mode) {
                    return true;
                }
            }
        }
        // Command 7 checks frequency limits after selecting by index. If the
        // new vendor codes are the only EDID modes, keep the old fallback
        // list reachable for callers that cannot use 24–30 Hz.
        if !ordinary && hdmi.iter().any(|codes| codes[0] != 0) {
            return FALLBACK_MODES.iter().copied().any(emit);
        }
        false
    }
}

/// Extracts monitor name string (EDID descriptor tag `0xfc`) into `out_name`.
pub fn extract_edid_monitor_name(edid: &[u8], out_name: &mut [u8]) -> usize {
    if !edid_base_block_valid(edid) || out_name.is_empty() {
        return 0;
    }
    let mut slot = 0usize;
    while slot < 4 {
        let off = 54 + slot * 18;
        if edid[off] == 0 && edid[off + 1] == 0 && edid[off + 2] == 0 && edid[off + 3] == 0xfc {
            let src = &edid[off + 5..off + 18];
            let mut len = 0usize;
            while len < src.len() && len + 1 < out_name.len() {
                let ch = src[len];
                if ch == b'\n' || ch == b'\r' || ch == 0 {
                    break;
                }
                out_name[len] = ch;
                len += 1;
            }
            while len > 0 && out_name[len - 1] == b' ' {
                len -= 1;
            }
            out_name[len] = 0;
            return len;
        }
        slot += 1;
    }
    0
}

#[cfg(test)]
mod tests {
    use super::*;

    extern crate std;
    std::thread_local! {
        pub(super) static TIMING_VISITS: core::cell::Cell<usize> = const { core::cell::Cell::new(0) };
    }

    // Exercise the bytes returned by the standalone modeset module.
    fn virtual_edid() -> [u8; 128] {
        let mut bytes = include_str!("../../../../kernel-open/nvidia-modeset/virtual_edid.inc")
            .trim_end()
            .trim_end_matches(',')
            .split(',')
            .map(|byte| u8::from_str_radix(byte.trim().strip_prefix("0x").unwrap(), 16).unwrap());
        let edid = core::array::from_fn(|_| bytes.next().expect("short virtual EDID"));
        assert!(bytes.next().is_none(), "long virtual EDID");
        edid
    }

    fn established_edid(bitmap: [u8; 3]) -> [u8; 128] {
        let mut edid = virtual_edid();
        edid[19] = 2; // An EDID 1.2 display can omit a preferred timing.
        edid[21..23].copy_from_slice(&[37, 23]);
        edid[24] &= !0x02;
        edid[35..38].copy_from_slice(&bitmap);
        edid[38..54].fill(1); // Unused standard timing slots.
        edid[54..72].fill(0); // No preferred DTD to mask the established timing.
        edid[57] = 0x10;
        update_block_checksum(&mut edid);
        edid
    }

    fn update_block_checksum(edid: &mut [u8; 128]) {
        edid[127] = 0u8.wrapping_sub(edid[..127].iter().copied().fold(0u8, u8::wrapping_add));
    }

    #[test]
    fn established_1280x1024_75_is_the_only_mode_when_only_its_bit_is_set() {
        let edid = established_edid([0, 0x01, 0]);
        let mut mode = NvkmsModeTiming::default();
        assert_eq!(validate_mode_index_from_edid(&edid, 0, &mut mode), 0);
        assert_eq!(mode.pixel_clock_khz, 135_000);
        assert_eq!(
            [mode.hdisplay, mode.hsync_start, mode.hsync_end, mode.htotal],
            [1280, 1296, 1440, 1688]
        );
        assert_eq!(
            [mode.vdisplay, mode.vsync_start, mode.vsync_end, mode.vtotal],
            [1024, 1025, 1028, 1066]
        );
        assert_eq!(mode.flags, MODE_FLAG_PHSYNC | MODE_FLAG_PVSYNC);
        assert_eq!(
            (mode.width_mm, mode.height_mm, mode.preferred),
            (370, 230, 0)
        );
        assert_eq!(validate_mode_index_from_edid(&edid, 1, &mut mode), 1);
    }

    #[test]
    fn established_dmt_bits_select_their_own_raster_and_monitor_size() {
        // EDID bytes 35 and 36 in wire order, pixel clocks in kHz and horizontal totals.
        let cases = [
            (0x2000u16, 25_175, 800),
            (0x0800, 31_500, 832),
            (0x0400, 31_500, 840),
            (0x0200, 36_000, 1024),
            (0x0100, 40_000, 1056),
            (0x0080, 50_000, 1040),
            (0x0040, 49_500, 1056),
            (0x0010, 44_900, 1264),
            (0x0008, 65_000, 1344),
            (0x0004, 75_000, 1328),
            (0x0002, 78_750, 1312),
            (0x0001, 135_000, 1688),
        ];
        let mut mode = NvkmsModeTiming::default();
        for (bit, clock, htotal) in cases {
            let [first, second] = bit.to_be_bytes();
            let edid = established_edid([first, second, 0x7f]); // Manufacturer-reserved bits.
            assert_eq!(validate_mode_index_from_edid(&edid, 0, &mut mode), 0);
            assert_eq!(
                (mode.pixel_clock_khz, mode.width_mm, mode.height_mm),
                (clock, 370, 230),
                "{bit:04x}"
            );
            assert_eq!(mode.htotal, htotal);
            assert_eq!(mode.image_size_mm, [0, 0], "{bit:04x}");
            let validate = |m: &NvkmsModeTiming| {
                validate_mode_timing(
                    m,
                    MAX_DISPLAY_WIDTH,
                    MAX_DISPLAY_HEIGHT,
                    MAX_PIXEL_CLOCK_KHZ,
                )
            };
            assert_eq!(validate(&mode), Ok(()));
            if bit == 0x0010 {
                assert_eq!(
                    mode.flags,
                    MODE_FLAG_PHSYNC | MODE_FLAG_PVSYNC | MODE_FLAG_INTERLACE
                );
                assert_eq!(
                    [mode.vdisplay, mode.vsync_start, mode.vsync_end, mode.vtotal],
                    [768, 768, 776, 817]
                );
                assert!((86_957..=86_958).contains(&mode.refresh_mhz));
                let mut invalid = mode;
                invalid.flags &= !MODE_FLAG_INTERLACE;
                assert_eq!(validate(&invalid), Err(EINVAL));
                invalid = mode;
                invalid.vsync_start -= 1;
                assert_eq!(validate(&invalid), Err(EINVAL));
            }
            assert_eq!(validate_mode_index_from_edid(&edid, 1, &mut mode), 1);
        }
    }

    #[test]
    fn established_mode_has_unknown_size_when_edid_only_specifies_aspect_ratio() {
        let mut edid = established_edid([0, 1, 0]);
        edid[19] = 4;
        edid[21..23].copy_from_slice(&[79, 0]); // EDID 1.4 landscape aspect ratio.
        update_block_checksum(&mut edid);
        let mut mode = NvkmsModeTiming::default();
        assert_eq!(validate_mode_index_from_edid(&edid, 0, &mut mode), 0);
        assert_eq!((mode.width_mm, mode.height_mm), (0, 0));
    }

    #[test]
    fn established_and_standard_timings_enumerate_past_fifteen_modes() {
        let mut edid = established_edid([0x2f, 0xdf, 0]);
        let (standard_timings, _) = edid[38..54].as_chunks_mut::<2>();
        for (i, slot) in standard_timings.iter_mut().enumerate() {
            *slot = [0x91, 0x40 + i as u8];
        }
        update_block_checksum(&mut edid);
        let mut mode = NvkmsModeTiming::default();
        for (index, clock) in [(8, 65_000), (9, 40_000), (10, 25_175)] {
            assert_eq!(validate_mode_index_from_edid(&edid, index, &mut mode), 0);
            assert_eq!(mode.pixel_clock_khz, clock);
        }
        assert_eq!(validate_mode_index_from_edid(&edid, 19, &mut mode), 0);
        assert_eq!(validate_mode_index_from_edid(&edid, 20, &mut mode), 1);
    }

    #[test]
    fn cta_short_video_blocks_require_revision_three_or_later() {
        // Stock 580.178.04 _nv002493kms returns before entering the
        // _nv003302kms data-block decoder for revisions 0, 1 and 2.
        for revision in [0u8, 1, 2, 3, 4, 255] {
            let mut edid = [0u8; 256];
            edid[..128].copy_from_slice(&virtual_edid());
            edid[126] = 1;
            edid[127] = edid[..127].iter().fold(0u8, |sum, &b| sum.wrapping_sub(b));
            edid[128..134].copy_from_slice(&[2, revision, 6, 0, 0x41, 97]);
            edid[255] = edid[128..255]
                .iter()
                .fold(0u8, |sum, &b| sum.wrapping_sub(b));
            let mut found = false;
            let mut mode = NvkmsModeTiming::default();
            for index in 0..128 {
                if validate_mode_index_from_edid(&edid, index, &mut mode) != 0 {
                    break;
                }
                if mode.hdisplay == 3840 && mode.vdisplay == 2160 && mode.pixel_clock_khz == 593_410
                {
                    found = true;
                }
            }
            assert_eq!(found, revision >= 3, "CTA revision {revision}");
        }
    }

    fn cta_video_edid(vics: &[u8]) -> std::vec::Vec<u8> {
        assert!(vics.len() <= 31);
        let mut base = established_edid([0; 3]);
        base[126] = 1;
        update_block_checksum(&mut base);
        let mut ext = [0u8; 128];
        let len = vics.len() as u8;
        ext[..5].copy_from_slice(&[2, 3, 5 + len, 0, 0x40 | len]);
        ext[5..5 + vics.len()].copy_from_slice(vics);
        update_block_checksum(&mut ext);
        [base, ext].concat()
    }

    #[test]
    fn cta_480p_and_576p_aspect_pairs_select_their_wire_rasters() {
        let v480 = [480, 489, 495, 525];
        let v576 = [576, 581, 586, 625];
        let h480 = [720, 736, 798, 858];
        let h576 = [720, 732, 796, 864];
        let neg = MODE_FLAG_NHSYNC | MODE_FLAG_NVSYNC;
        let pos_v = MODE_FLAG_NHSYNC | MODE_FLAG_PVSYNC;
        // The two picture aspect ratios encode the same timings.
        #[rustfmt::skip]
        let cases = [
            ([17, 18], 27_000, 50_000, h576, v576, neg),
            ([2, 3], 27_000, 59_940, h480, v480, neg),
            ([14, 15], 54_000, 59_940, [1440, 1472, 1596, 1716], v480, neg),
            ([29, 30], 54_000, 50_000, [1440, 1464, 1592, 1728], v576, pos_v),
            ([35, 36], 108_000, 59_940, [2880, 2944, 3192, 3432], v480, neg),
            ([37, 38], 108_000, 50_000, [2880, 2928, 3184, 3456], v576, neg),
            ([42, 43], 54_000, 100_000, h576, v576, neg),
            ([48, 49], 54_000, 119_880, h480, v480, neg),
            ([52, 53], 108_000, 200_000, h576, v576, neg),
            ([56, 57], 108_000, 239_760, h480, v480, neg),
        ];
        let mut mode = NvkmsModeTiming::default();
        for ([a, b], clock, rate, h, v, flags) in cases {
            for edid in [
                cta_video_edid(&[a]),
                cta_video_edid(&[b]),
                cta_video_edid(&[a | 0x80, b]),
            ] {
                assert_eq!(validate_mode_index_from_edid(&edid, 0, &mut mode), 0);
                assert_eq!(
                    (mode.pixel_clock_khz, mode.refresh_mhz),
                    (clock, rate),
                    "VICs {a}/{b}"
                );
                assert_eq!(
                    [mode.hdisplay, mode.hsync_start, mode.hsync_end, mode.htotal],
                    h
                );
                assert_eq!(
                    [mode.vdisplay, mode.vsync_start, mode.vsync_end, mode.vtotal],
                    v
                );
                assert_eq!(mode.flags, flags);
                assert_eq!(mode.source, MODE_SOURCE_EDID);
                assert_eq!(validate_mode_index_from_edid(&edid, 1, &mut mode), 1);
            }
        }
    }

    #[test]
    fn cta_1080i_video_codes_report_the_wire_raster_and_field_rate() {
        let edid = cta_video_edid(&[0x85, 20, 39, 40, 46]);
        let mut mode = NvkmsModeTiming::default();
        let pos = MODE_FLAG_PHSYNC | MODE_FLAG_PVSYNC | MODE_FLAG_INTERLACE;
        let neg_v = MODE_FLAG_PHSYNC | MODE_FLAG_NVSYNC | MODE_FLAG_INTERLACE;
        // Stock mode-index replies for CTA VIC 5, 20, 39, 40 and 46.
        let rows = [
            (74_180, 59_940, [2008, 2052, 2200], [1084, 1094, 1124], pos),
            (74_250, 50_000, [2448, 2492, 2640], [1084, 1094, 1124], pos),
            (
                72_060,
                50_000,
                [1952, 2120, 2304],
                [1126, 1136, 1250],
                neg_v,
            ),
            (
                148_500,
                100_000,
                [2448, 2492, 2640],
                [1084, 1094, 1124],
                pos,
            ),
            (
                148_350,
                119_880,
                [2008, 2052, 2200],
                [1084, 1094, 1124],
                pos,
            ),
        ];
        for (i, (clock, rate, h, v, flags)) in rows.into_iter().enumerate() {
            assert_eq!(validate_mode_index_from_edid(&edid, i as u32, &mut mode), 0);
            assert_eq!((mode.hdisplay, mode.vdisplay), (1920, 1080));
            assert_eq!((mode.pixel_clock_khz, mode.refresh_mhz), (clock, rate));
            assert_eq!([mode.hsync_start, mode.hsync_end, mode.htotal], h);
            assert_eq!([mode.vsync_start, mode.vsync_end, mode.vtotal], v);
            assert_eq!(mode.flags, flags);
            assert_eq!(mode.source, MODE_SOURCE_EDID);
            assert!(validate_mode_timing(
                &mode,
                MAX_DISPLAY_WIDTH,
                MAX_DISPLAY_HEIGHT,
                MAX_PIXEL_CLOCK_KHZ
            )
            .is_ok());
        }
        assert_eq!(validate_mode_index_from_edid(&edid, 5, &mut mode), 1);
    }

    #[test]
    fn cta_720p_and_1080p_video_codes_match_stock_rasters_and_polarities() {
        let pos = MODE_FLAG_PHSYNC | MODE_FLAG_PVSYNC;
        let neg_h = MODE_FLAG_NHSYNC | MODE_FLAG_PVSYNC;
        let v720 = [720, 725, 730, 750];
        let v1080 = [1080, 1084, 1089, 1125];
        #[rustfmt::skip]
        let cases: &[(&[u8], u32, u32, [u32; 4], [u32; 4], u32)] = &[
            // 1280x720p (16:9 and 64:27 pairs plus VIC 62 negative-HSync quirk)
            (&[4, 69], 74_180, 59_940, [1280, 1390, 1430, 1650], v720, pos),
            (&[19, 68], 74_250, 50_000, [1280, 1720, 1760, 1980], v720, pos),
            (&[41, 70], 148_500, 100_000, [1280, 1720, 1760, 1980], v720, pos),
            (&[47, 71], 148_350, 119_880, [1280, 1390, 1430, 1650], v720, pos),
            (&[60, 65], 59_340, 23_976, [1280, 3040, 3080, 3300], v720, pos),
            (&[61, 66], 74_250, 25_000, [1280, 3700, 3740, 3960], v720, pos),
            (&[62], 74_180, 29_970, [1280, 3040, 3080, 3300], v720, neg_h),
            (&[67], 74_180, 29_970, [1280, 3040, 3080, 3300], v720, pos),
            (&[108, 109], 89_910, 47_950, [1280, 2240, 2280, 2500], v720, pos),
            // 1680x720p (64:27)
            (&[79], 59_340, 23_976, [1680, 3040, 3080, 3300], v720, pos),
            (&[80], 59_400, 25_000, [1680, 2908, 2948, 3168], v720, pos),
            (&[81], 59_340, 29_970, [1680, 2380, 2420, 2640], v720, pos),
            (&[82], 82_500, 50_000, [1680, 1940, 1980, 2200], v720, pos),
            (&[83], 98_900, 59_940, [1680, 1940, 1980, 2200], v720, pos),
            (&[84], 165_000, 100_000, [1680, 1740, 1780, 2000], [720, 725, 730, 825], pos),
            (&[85], 197_800, 119_880, [1680, 1740, 1780, 2000], [720, 725, 730, 825], pos),
            (&[110], 98_900, 47_950, [1680, 2490, 2530, 2750], v720, pos),
            // 1920x1080p (16:9 and 64:27 pairs, including VIC 33 25 Hz and VIC 64 100 Hz)
            (&[32, 72], 74_180, 23_976, [1920, 2558, 2602, 2750], v1080, pos),
            (&[33, 73], 74_250, 25_000, [1920, 2448, 2492, 2640], v1080, pos),
            (&[34, 74], 74_180, 29_970, [1920, 2008, 2052, 2200], v1080, pos),
            (&[111, 112], 148_350, 47_950, [1920, 2558, 2602, 2750], v1080, pos),
            (&[31, 75], 148_500, 50_000, [1920, 2448, 2492, 2640], v1080, pos),
            (&[16, 76], 148_350, 59_940, [1920, 2008, 2052, 2200], v1080, pos),
            (&[64, 77], 297_000, 100_000, [1920, 2448, 2492, 2640], v1080, pos),
            (&[63, 78], 296_700, 119_880, [1920, 2008, 2052, 2200], v1080, pos),
            // 2560x1080p (64:27 ultrawide)
            (&[86], 98_900, 23_976, [2560, 3558, 3602, 3750], [1080, 1084, 1089, 1100], pos),
            (&[87], 90_000, 25_000, [2560, 3008, 3052, 3200], v1080, pos),
            (&[88], 118_680, 29_970, [2560, 3328, 3372, 3520], v1080, pos),
            (&[113], 197_790, 47_950, [2560, 3558, 3602, 3750], [1080, 1084, 1089, 1100], pos),
            (&[89], 185_630, 50_000, [2560, 3108, 3152, 3300], v1080, pos),
            (&[90], 197_800, 59_940, [2560, 2808, 2852, 3000], [1080, 1084, 1089, 1100], pos),
            (&[91], 371_250, 100_000, [2560, 2778, 2822, 2970], [1080, 1084, 1089, 1250], pos),
            (&[92], 494_510, 119_880, [2560, 3108, 3152, 3300], [1080, 1084, 1089, 1250], pos),
        ];
        let mut mode = NvkmsModeTiming::default();
        for &(vics, clock, rate, h, v, flags) in cases {
            let edid = cta_video_edid(vics);
            assert_eq!(validate_mode_index_from_edid(&edid, 0, &mut mode), 0);
            assert_eq!(
                (mode.pixel_clock_khz, mode.refresh_mhz),
                (clock, rate),
                "VICs {vics:?}"
            );
            assert_eq!(
                [mode.hdisplay, mode.hsync_start, mode.hsync_end, mode.htotal],
                h,
                "VICs {vics:?}"
            );
            assert_eq!(
                [mode.vdisplay, mode.vsync_start, mode.vsync_end, mode.vtotal],
                v,
                "VICs {vics:?}"
            );
            assert_eq!(mode.flags, flags, "VICs {vics:?}");
            assert_eq!(
                validate_mode_timing(
                    &mode,
                    MAX_DISPLAY_WIDTH,
                    MAX_DISPLAY_HEIGHT,
                    MAX_PIXEL_CLOCK_KHZ
                ),
                Ok(())
            );
            assert_eq!(
                validate_mode_index_from_edid(&edid, 1, &mut mode),
                1,
                "VICs {vics:?} should collapse identical aspect-pair rasters"
            );
        }
    }

    #[test]
    fn cta_480i_240p_576i_288p_and_5k_8k_video_codes_match_stock_table() {
        let neg = MODE_FLAG_NHSYNC | MODE_FLAG_NVSYNC;
        let neg_i = neg | MODE_FLAG_INTERLACE;
        let pos = MODE_FLAG_PHSYNC | MODE_FLAG_PVSYNC;
        let h1440_480 = [1440, 1478, 1602, 1716];
        let h2880_480 = [2880, 2956, 3204, 3432];
        let v480i = [480, 488, 494, 524];
        let h1440_576 = [1440, 1464, 1590, 1728];
        let h2880_576 = [2880, 2928, 3180, 3456];
        let v576i = [576, 580, 586, 624];
        let v288p = [288, 290, 293, 312];
        #[rustfmt::skip]
        let cases: &[(&[u8], u32, u32, [u32; 4], [u32; 4], u32)] = &[
            // 480i and 240p (note VIC 12/13 use vfp=5 while VIC 8/9 use vfp=4)
            (&[6, 7], 27_000, 59_940, h1440_480, v480i, neg_i),
            (&[8, 9], 27_050, 59_940, h1440_480, [240, 244, 247, 263], neg),
            (&[10, 11], 54_000, 59_940, h2880_480, v480i, neg_i),
            (&[12, 13], 54_100, 59_940, h2880_480, [240, 245, 248, 263], neg),
            (&[50, 51], 54_000, 119_880, h1440_480, v480i, neg_i),
            (&[58, 59], 108_000, 239_760, h1440_480, v480i, neg_i),
            // 576i and 288p
            (&[21, 22], 27_000, 50_000, h1440_576, v576i, neg_i),
            (&[23, 24], 26_960, 50_000, h1440_576, v288p, neg),
            (&[25, 26], 54_000, 50_000, h2880_576, v576i, neg_i),
            (&[27, 28], 53_910, 50_000, h2880_576, v288p, neg),
            (&[44, 45], 54_000, 100_000, h1440_576, v576i, neg_i),
            (&[54, 55], 108_000, 200_000, h1440_576, v576i, neg_i),
            // 5120x2160p (5K2K; VIC 193 reports exact 120.000 Hz in stock EIA861B)
            (&[121], 395_600, 23_976, [5120, 7116, 7204, 7500], [2160, 2168, 2178, 2200], pos),
            (&[122], 396_000, 25_000, [5120, 6816, 6904, 7200], [2160, 2168, 2178, 2200], pos),
            (&[123], 395_600, 29_970, [5120, 5784, 5872, 6000], [2160, 2168, 2178, 2200], pos),
            (&[124], 741_730, 47_950, [5120, 5866, 5954, 6250], [2160, 2168, 2178, 2475], pos),
            (&[125], 742_500, 50_000, [5120, 6216, 6304, 6600], [2160, 2168, 2178, 2250], pos),
            (&[126], 741_760, 59_940, [5120, 5284, 5372, 5500], [2160, 2168, 2178, 2250], pos),
            (&[127], 1_485_000, 100_000, [5120, 6216, 6304, 6600], [2160, 2168, 2178, 2250], pos),
            (&[193], 1_485_000, 120_000, [5120, 5284, 5372, 5500], [2160, 2168, 2178, 2250], pos),
            // 7680x4320p (8K) and 10240x4320p (10K)
            (&[194, 202], 1_186_810, 23_976, [7680, 10_232, 10_408, 11_000], [4320, 4336, 4356, 4500], pos),
            (&[195, 203], 1_188_000, 25_000, [7680, 10_032, 10_208, 10_800], [4320, 4336, 4356, 4400], pos),
            (&[196, 204], 1_186_810, 29_970, [7680, 8232, 8408, 9000], [4320, 4336, 4356, 4400], pos),
            (&[197, 205], 2_373_530, 47_950, [7680, 10_232, 10_408, 11_000], [4320, 4336, 4356, 4500], pos),
            (&[198, 206], 2_376_000, 50_000, [7680, 10_032, 10_208, 10_800], [4320, 4336, 4356, 4400], pos),
            (&[199, 207], 2_373_620, 59_940, [7680, 8232, 8408, 9000], [4320, 4336, 4356, 4400], pos),
            (&[200, 208], 4_752_000, 100_000, [7680, 9792, 9968, 10_560], [4320, 4336, 4356, 4500], pos),
            (&[201, 209], 4_747_250, 119_880, [7680, 8032, 8208, 8800], [4320, 4336, 4356, 4500], pos),
            (&[210], 1_483_520, 23_976, [10_240, 11_732, 11_908, 12_500], [4320, 4336, 4356, 4950], pos),
            (&[211], 1_485_000, 25_000, [10_240, 12_732, 12_908, 13_500], [4320, 4336, 4356, 4400], pos),
            (&[212], 1_483_520, 29_970, [10_240, 10_528, 10_704, 11_000], [4320, 4336, 4356, 4500], pos),
            (&[213], 2_966_910, 47_950, [10_240, 11_732, 11_908, 12_500], [4320, 4336, 4356, 4950], pos),
            (&[214], 2_970_000, 50_000, [10_240, 12_732, 12_908, 13_500], [4320, 4336, 4356, 4400], pos),
            (&[215], 2_967_030, 59_940, [10_240, 10_528, 10_704, 11_000], [4320, 4336, 4356, 4500], pos),
            (&[216], 5_940_000, 100_000, [10_240, 12_432, 12_608, 13_200], [4320, 4336, 4356, 4500], pos),
            (&[217], 5_934_060, 119_880, [10_240, 10_528, 10_704, 11_000], [4320, 4336, 4356, 4500], pos),
        ];
        let mut mode = NvkmsModeTiming::default();
        for &(vics, clock, rate, h, v, flags) in cases {
            let edid = cta_video_edid(vics);
            if clock > MAX_PIXEL_CLOCK_KHZ {
                // In the table, but not offered: the ioctl could never accept it.
                for &vic in vics {
                    assert!(cta_vic_timing(vic, 0, 0).is_none(), "VIC {vic}");
                }
                mode = cta_vic_table(vics[0], 0, 0).unwrap_or_else(|| panic!("VICs {vics:?}"));
            } else {
                assert_eq!(validate_mode_index_from_edid(&edid, 0, &mut mode), 0);
                assert_eq!(
                    validate_mode_index_from_edid(&edid, 1, &mut NvkmsModeTiming::default()),
                    1,
                    "VICs {vics:?}"
                );
            }
            assert_eq!(
                (mode.pixel_clock_khz, mode.refresh_mhz),
                (clock, rate),
                "VICs {vics:?}"
            );
            assert_eq!(
                [mode.hdisplay, mode.hsync_start, mode.hsync_end, mode.htotal],
                h,
                "VICs {vics:?}"
            );
            assert_eq!(
                [mode.vdisplay, mode.vsync_start, mode.vsync_end, mode.vtotal],
                v,
                "VICs {vics:?}"
            );
            assert_eq!(mode.flags, flags, "VICs {vics:?}");
        }
    }

    #[test]
    fn cta_video_codes_above_the_clock_limit_do_not_replace_the_fallback_list() {
        let mut mode = NvkmsModeTiming::default();
        // VIC 200 (7680x4320 at 100 Hz) needs 4,752 MHz, above MAX_PIXEL_CLOCK_KHZ.
        let only_over_limit = cta_video_edid(&[200]);
        let fallback_count = FALLBACK_MODES.len() as u32;
        for index in 0..fallback_count {
            assert_eq!(
                validate_mode_index_from_edid(&only_over_limit, index, &mut mode),
                0
            );
            assert_eq!(mode.source, MODE_SOURCE_VESA, "index {index}");
        }
        assert_eq!(
            validate_mode_index_from_edid(&only_over_limit, fallback_count, &mut mode),
            1
        );

        // A usable code beside it is the only mode offered.
        let mixed = cta_video_edid(&[200, 16]);
        assert_eq!(validate_mode_index_from_edid(&mixed, 0, &mut mode), 0);
        assert_eq!(
            (mode.hdisplay, mode.vdisplay, mode.source),
            (1920, 1080, MODE_SOURCE_EDID)
        );
        assert_eq!(validate_mode_index_from_edid(&mixed, 1, &mut mode), 1);
    }

    #[test]
    fn cta_vic_table_covers_every_valid_code_and_rejects_forbidden_and_reserved() {
        let mut valid_count = 0usize;
        let mut offered_count = 0usize;
        for vic in 0u8..=255 {
            let expected_some = (1..=127).contains(&vic) || (193..=219).contains(&vic);
            let res = cta_vic_table(vic, 600, 340);
            assert_eq!(res.is_some(), expected_some, "VIC {vic}");
            let offered = cta_vic_timing(vic, 600, 340);
            assert_eq!(
                offered.is_some(),
                res.is_some_and(|m| m.pixel_clock_khz <= MAX_PIXEL_CLOCK_KHZ),
                "VIC {vic}"
            );
            offered_count += usize::from(offered.is_some());
            if let Some(m) = res {
                valid_count += 1;
                assert!(
                    m.hdisplay < m.hsync_start
                        && m.hsync_start < m.hsync_end
                        && m.hsync_end < m.htotal
                );
                assert!(
                    m.vdisplay < m.vsync_start
                        && m.vsync_start < m.vsync_end
                        && m.vsync_end < m.vtotal
                );
                assert!(m.htotal <= 0x7fff && m.vtotal <= 0x7fff);
                assert!(m.pixel_clock_khz > 0 && m.refresh_mhz > 0);
            }
        }
        assert_eq!(valid_count, 154);
        // 200, 201, 208, 209 and 213..=217 are above MAX_PIXEL_CLOCK_KHZ.
        assert_eq!(offered_count, 145);

        // A real desktop monitor's CTA Video Data Block (15 SVDs including VIC 7, 22, 33).
        let edid = cta_video_edid(&[1, 3, 4, 5, 7, 16, 18, 19, 20, 22, 31, 32, 33, 34, 63]);
        let mut mode = NvkmsModeTiming::default();
        let mut count = 0u32;
        let mut saw_1080p25 = false;
        while validate_mode_index_from_edid(&edid, count, &mut mode) == 0 {
            if mode.hdisplay == 1920 && mode.vdisplay == 1080 && mode.refresh_mhz == 25_000 {
                saw_1080p25 = true;
            }
            count += 1;
        }
        assert_eq!(count, 15);
        assert!(saw_1080p25);
    }

    #[test]
    fn cta_short_video_descriptors_select_the_stock_clock_and_refresh() {
        let mut edid = [0u8; 256];
        edid[..8].copy_from_slice(&[0x00, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0x00]);
        edid[18..20].copy_from_slice(&[1, 4]);
        edid[38..54].fill(0x01);
        edid[126] = 1;
        edid[127] = edid[..127].iter().fold(0u8, |sum, &b| sum.wrapping_sub(b));
        edid[128..133].copy_from_slice(&[2, 3, 6, 0, 0x41]);

        for (vic, clock_khz, refresh_mhz) in [
            (63, 296_700, 119_880),
            (63 | 0x80, 296_700, 119_880),
            (1, 25_170, 59_940),
            (2, 27_000, 59_940),
            (3, 27_000, 59_940),
            (4, 74_180, 59_940),
            (16, 148_350, 59_940),
            (19, 74_250, 50_000),
            (31, 148_500, 50_000),
            (32, 74_180, 23_976),
            (34, 74_180, 29_970),
            (93, 296_700, 23_976),
            (95, 296_700, 29_970),
            (96, 594_000, 50_000),
            (97, 593_410, 59_940),
            (117, 1_188_000, 100_000),
            (118, 1_186_810, 119_880),
        ] {
            edid[133] = vic;
            edid[255] = edid[128..255]
                .iter()
                .fold(0u8, |sum, &b| sum.wrapping_sub(b));
            let mut mode = NvkmsModeTiming::default();
            assert_eq!(validate_mode_index_from_edid(&edid, 0, &mut mode), 0);
            assert_eq!(
                (mode.pixel_clock_khz, mode.refresh_mhz),
                (clock_khz, refresh_mhz),
                "SVD {vic}"
            );
            assert_eq!(validate_mode_index_from_edid(&edid, 1, &mut mode), 1);
        }
    }

    #[test]
    fn dtd_sync_types_use_their_own_polarity_bits() {
        // 2000x1000 from the v4l-utils Dell UP2715K / Optomedia CMV535 capture.
        let mut dtd = [
            0xf1, 0x40, 0xd0, 0xa0, 0x72, 0xe8, 0x26, 0x30, 0x80, 0xd0, 0x3a, 0x00, 0x58, 0x54,
            0x21, 0x00, 0x00, 0x14,
        ];
        let mode = parse_dtd(&dtd, 0, 0, false).unwrap();
        assert_eq!((mode.hdisplay, mode.vdisplay), (2000, 1000));
        assert_eq!(mode.flags, MODE_FLAG_NHSYNC | MODE_FLAG_PVSYNC);
        for (sync_type, expected) in [
            (0x00, [6, 6, 6, 6]),  // analog composite
            (0x08, [6, 6, 6, 6]),  // bipolar analog composite
            (0x10, [6, 5, 6, 5]),  // digital composite, with/without serrations
            (0x18, [10, 9, 6, 5]), // digital separate
        ] {
            for (control, flags) in expected.into_iter().enumerate() {
                dtd[17] = sync_type | (control as u8) << 1;
                let mode = parse_dtd(&dtd, 0, 0, false).unwrap();
                assert_eq!(mode.flags, flags, "DTD flags {:#04x}", dtd[17]);
            }
        }
    }

    #[test]
    fn fixed_mode_virtual_edid_advertises_range_limits_only() {
        let edid = virtual_edid();
        assert_eq!(edid[24] & 1, 0, "continuous frequencies advertised");
        let (descriptors, _) = edid[54..126].as_chunks::<18>();
        let range = descriptors
            .iter()
            .find(|d| d[..4] == [0, 0, 0, 0xfd])
            .expect("display range limits descriptor");
        assert_eq!(range[10], 0x01, "fixed-mode display timing support");
    }

    #[test]
    fn dtd_image_dimensions_are_independent_of_monitor_size() {
        let edid = virtual_edid();
        let mut dtd = [0; 18];
        dtd.copy_from_slice(&edid[54..72]);
        for (width, height, image) in [
            (0u16, 0u16, [0, 0]),
            (587, 330, [587, 330]),
            (0, 300, [0, 300]),
            (470, 0, [470, 0]),
            (1, 0, [1, 0]),
            (2, 0, [2, 0]),
            (3, 0, [3, 0]),
            (4, 0, [4, 0]),
            (1, 1, [0, 0]),
            (5, 4, [0, 0]),
            (4, 3, [0, 0]),
            (15, 9, [0, 0]),
            (16, 9, [0, 0]),
            (16, 10, [0, 0]),
            (64, 27, [0, 0]),
            (256, 135, [0, 0]),
            (32, 9, [32, 9]),
        ] {
            dtd[12] = width as u8;
            dtd[13] = height as u8;
            dtd[14] = (((width >> 8) << 4) | (height >> 8)) as u8;
            let mode = parse_dtd(&dtd, 530, 300, false).unwrap();
            assert_eq!(mode.image_size_mm, image, "{width} by {height}");
        }

        let mut mode = NvkmsModeTiming::default();
        assert_eq!(validate_mode_index_from_edid(&edid, 1, &mut mode), 0);
        assert_eq!(mode.image_size_mm, [0, 0]);
        assert_eq!((mode.width_mm, mode.height_mm), (530, 300));
    }

    #[test]
    fn edid_size_requires_both_axes_unless_the_dtd_supplies_its_own() {
        for (size, expected) in [
            ([79, 0], (0, 0)),
            ([0, 79], (0, 0)),
            ([0, 0], (0, 0)),
            ([53, 30], (530, 300)),
        ] {
            let mut edid = virtual_edid();
            edid[21..23].copy_from_slice(&size);
            for (image_size, dtd_expected) in [([0, 0, 0], expected), ([8, 41, 0x21], (520, 297))] {
                edid[66..69].copy_from_slice(&image_size);
                edid[127] =
                    0u8.wrapping_sub(edid[..127].iter().fold(0u8, |a, b| a.wrapping_add(*b)));
                let mut mode = NvkmsModeTiming::default();
                assert_eq!(validate_mode_index_from_edid(&edid, 0, &mut mode), 0);
                assert_eq!((mode.width_mm, mode.height_mm), dtd_expected);
                assert_eq!(validate_mode_index_from_edid(&edid, 1, &mut mode), 0);
                assert_eq!((mode.width_mm, mode.height_mm), expected);
            }
        }
    }

    #[test]
    fn virtual_edid_parses_1080p_preferred_and_standard_modes() {
        let edid = virtual_edid();
        assert!(edid_base_block_valid(&edid));
        let mut mode = NvkmsModeTiming::default();
        assert_eq!(validate_mode_index_from_edid(&edid, 0, &mut mode), 0);
        assert_eq!(mode.hdisplay, 1920);
        assert_eq!(mode.vdisplay, 1080);
        assert_eq!(mode.pixel_clock_khz, 148_500);
        assert_eq!(mode.htotal, 2200);
        assert_eq!(mode.vtotal, 1125);
        assert_eq!(mode.preferred, 1);

        let mut count = 0u32;
        while validate_mode_index_from_edid(&edid, count, &mut mode) == 0 {
            assert_eq!(
                validate_mode_timing(
                    &mode,
                    MAX_DISPLAY_WIDTH,
                    MAX_DISPLAY_HEIGHT,
                    MAX_PIXEL_CLOCK_KHZ
                ),
                Ok(())
            );
            count += 1;
            assert!(count < 32);
        }
        assert!(count >= 5);

        let mut name = [0u8; 32];
        let nlen = extract_edid_monitor_name(&edid, &mut name);
        assert_eq!(&name[..nlen], b"NVDRIVER DP");
    }

    #[test]
    fn displayid_detailed_rasters_are_available_by_mode_index() {
        // Type I timing from the v4l-utils lg-34gn850b-dp capture.
        let lg = [
            0x66, 0x38, 0x01, 0x86, 0x6f, 0x0d, 0xef, 0x00, 0x2f, 0x80, 0x1f, 0x00, 0x9f, 0x05,
            0x45, 0x00, 0x02, 0x00, 0x09, 0x00,
        ];
        for (version, tag, revision, clock, preferred) in [
            (0x12, 0x03, 1, 799_750u32, 1),
            (0x20, 0x22, 1, 799_751, 1),
            (0x20, 0x22, 2, 799_751, 0),
        ] {
            let mut edid = [0u8; 256];
            edid[..128].copy_from_slice(&virtual_edid());
            edid[35..126].fill(0);
            edid[126] = 1;
            let checksum =
                |b: &[u8]| 0u8.wrapping_sub(b.iter().fold(0u8, |a, v| a.wrapping_add(*v)));
            edid[127] = checksum(&edid[..127]);
            let ext = &mut edid[128..];
            ext[..8].copy_from_slice(&[0x70, version, 23, 0, 0, tag, revision, 20]);
            ext[8..28].copy_from_slice(&lg);
            if tag == 0x22 {
                ext[8..11].copy_from_slice(&(clock - 1).to_le_bytes()[..3]);
            }
            ext[28] = checksum(&ext[1..28]);
            ext[127] = checksum(&ext[..127]);
            let mut mode = NvkmsModeTiming::default();
            assert_eq!(validate_mode_index_from_edid(&edid, 0, &mut mode), 0);
            assert_eq!((mode.pixel_clock_khz, mode.preferred), (clock, preferred));
            assert_eq!(
                (mode.hdisplay, mode.hsync_start, mode.hsync_end, mode.htotal),
                (3440, 3488, 3520, 3680)
            );
            assert_eq!(
                (mode.vdisplay, mode.vsync_start, mode.vsync_end, mode.vtotal),
                (1440, 1443, 1453, 1510)
            );
            assert_eq!(mode.flags, MODE_FLAG_PHSYNC | MODE_FLAG_NVSYNC);
            assert_eq!(
                validate_mode_timing(
                    &mode,
                    MAX_DISPLAY_WIDTH,
                    MAX_DISPLAY_HEIGHT,
                    MAX_PIXEL_CLOCK_KHZ
                ),
                Ok(())
            );
            assert_eq!(validate_mode_index_from_edid(&edid, 1, &mut mode), 1);
        }
    }

    #[test]
    fn preferred_dtd_follows_the_feature_byte_for_legacy_edids() {
        let mut edid = virtual_edid();
        // Make room for a second DTD. CTA 1080p120 uses the 1080p60 raster at twice the clock.
        edid.copy_within(54..108, 72);
        edid[72..74].copy_from_slice(&29_700u16.to_le_bytes()); // 297 MHz in 10 kHz units.
        for (revision, feature, first_preferred) in [
            (1, 0, 0),
            (1, 2, 1),
            (2, 0, 0),
            (2, 2, 1),
            (3, 0, 0),
            (3, 2, 1),
            (4, 0, 1),
            (4, 2, 1),
        ] {
            edid[19] = revision;
            edid[24] = feature;
            update_block_checksum(&mut edid);
            for (index, refresh_mhz, preferred) in [(0, 60_000, first_preferred), (1, 120_000, 0)] {
                let mut mode = NvkmsModeTiming::default();
                assert_eq!(validate_mode_index_from_edid(&edid, index, &mut mode), 0);
                assert_eq!(
                    (mode.hdisplay, mode.vdisplay, mode.refresh_mhz),
                    (1920, 1080, refresh_mhz)
                );
                assert_eq!(
                    mode.preferred, preferred,
                    "EDID 1.{revision}, feature {feature:#04x}, mode index {index}"
                );
            }
        }
    }

    #[test]
    fn impossible_indices_leave_output_untouched() {
        let base_edid = virtual_edid();
        let sentinel = NvkmsModeTiming {
            pixel_clock_khz: 17,
            ..Default::default()
        };
        for index in [15, 63, u32::MAX] {
            let mut out = sentinel;
            assert_eq!(
                validate_mode_index_from_edid(&base_edid, index, &mut out),
                1
            );
            assert_eq!(out.pixel_clock_khz, 17);
        }
        let mut edid = [0u8; 256];
        edid[..128].copy_from_slice(&base_edid);
        edid[126] = 1;
        edid[127] = edid[127].wrapping_sub(1);
        edid[128] = 2;
        // Each possible DTD start byte, including malformed/truncated data.
        for start in 0..=255u8 {
            edid[130] = start;
            edid[255] = 0;
            edid[255] =
                0u8.wrapping_sub(edid[128..255].iter().fold(0u8, |a, &b| a.wrapping_add(b)));
            let mut out = sentinel;
            assert_eq!(validate_mode_index_from_edid(&edid, u32::MAX, &mut out), 1);
            assert_eq!(out.pixel_clock_khz, 17);
        }
    }

    #[test]
    fn selected_mode_source_distinguishes_edid_from_builtin_timings() {
        let mut mode = NvkmsModeTiming::default();
        let mut edid = virtual_edid();
        assert_eq!(validate_mode_index_from_edid(&edid, 0, &mut mode), 0);
        assert_eq!((mode.source, mode.preferred), (MODE_SOURCE_EDID, 1));

        edid[35..126].fill(0);
        edid[127] = edid[..127].iter().fold(0u8, |sum, &b| sum.wrapping_sub(b));
        for timing in [&[][..], &edid[..]] {
            for index in 0..5 {
                assert_eq!(validate_mode_index_from_edid(timing, index, &mut mode), 0);
                assert_eq!((mode.source, mode.preferred), (MODE_SOURCE_VESA, 0));
            }
        }

        // The same 1024x768 timing comes from EDID when its established bit is set.
        edid[36] = 0x08;
        edid[127] = edid[127].wrapping_sub(0x08);
        assert_eq!(validate_mode_index_from_edid(&edid, 0, &mut mode), 0);
        assert_eq!((mode.hdisplay, mode.vdisplay), (1024, 768));
        assert_eq!((mode.source, mode.preferred), (MODE_SOURCE_EDID, 0));
    }

    #[test]
    fn fallback_modes_activate_when_edid_empty_or_corrupt() {
        let mut mode = NvkmsModeTiming::default();
        assert_eq!(validate_mode_index_from_edid(&[], 0, &mut mode), 0);
        assert_eq!(mode.hdisplay, 1920);
        assert_eq!(mode.vdisplay, 1080);
        assert_eq!(validate_mode_index_from_edid(&[], 5, &mut mode), 1);

        let mut bad = virtual_edid();
        bad[127] ^= 0xff;
        assert!(!edid_base_block_valid(&bad));
        assert_eq!(validate_mode_index_from_edid(&bad, 0, &mut mode), 0);
    }

    #[test]
    fn detailed_timing_reports_the_nearest_millihertz() {
        let mut edid = virtual_edid();
        let mut mode = NvkmsModeTiming::default();
        // Use the fixture's 2200 by 1125 raster with clocks on either side
        // of a half-millihertz boundary and one exact integer refresh.
        for (clock_10khz, expected) in [(14_838u16, 59_952), (14_837, 59_947), (14_850, 60_000)] {
            edid[54..56].copy_from_slice(&clock_10khz.to_le_bytes());
            edid[127] = edid[..127].iter().fold(0u8, |sum, &b| sum.wrapping_sub(b));
            assert_eq!(validate_mode_index_from_edid(&edid, 0, &mut mode), 0);
            assert_eq!(mode.refresh_mhz, expected);
        }
    }

    #[test]
    fn validate_mode_timing_rejects_invalid_rasters() {
        let good = FALLBACK_MODES[0];
        assert_eq!(
            validate_mode_timing(
                &good,
                MAX_DISPLAY_WIDTH,
                MAX_DISPLAY_HEIGHT,
                MAX_PIXEL_CLOCK_KHZ
            ),
            Ok(())
        );
        let mut bad = good;
        bad.pixel_clock_khz = 0;
        assert_eq!(
            validate_mode_timing(
                &bad,
                MAX_DISPLAY_WIDTH,
                MAX_DISPLAY_HEIGHT,
                MAX_PIXEL_CLOCK_KHZ
            ),
            Err(EINVAL)
        );
        let mut bad_h = good;
        bad_h.hsync_start = bad_h.hdisplay;
        assert_eq!(
            validate_mode_timing(
                &bad_h,
                MAX_DISPLAY_WIDTH,
                MAX_DISPLAY_HEIGHT,
                MAX_PIXEL_CLOCK_KHZ
            ),
            Err(EINVAL)
        );
        let mut bad_tot = good;
        bad_tot.htotal = 0x8000;
        assert_eq!(
            validate_mode_timing(
                &bad_tot,
                MAX_DISPLAY_WIDTH,
                MAX_DISPLAY_HEIGHT,
                MAX_PIXEL_CLOCK_KHZ
            ),
            Err(EINVAL)
        );
    }

    #[test]
    fn distinct_refresh_rates_interlaced_dtd_and_cta_vic_modes_enumerate() {
        // A repeated preferred DTD collapses; a 62 Hz raster stays distinct.
        let mut edid = virtual_edid();
        edid.copy_within(54..72, 72);
        edid.copy_within(54..72, 90);
        edid[90..92].copy_from_slice(&15_345u16.to_le_bytes());
        update_block_checksum(&mut edid);
        let mut selected = NvkmsModeTiming::default();
        assert_eq!(validate_mode_index_from_edid(&edid, 1, &mut selected), 0);
        assert_eq!((selected.pixel_clock_khz, selected.preferred), (153_450, 0));

        // 2. Interlaced 1080i DTD (540 field lines) normalizes to 1080 frame lines.
        let dtd_1080i: [u8; 18] = [
            0x01, 0x1d, // 74.25 MHz
            0x80, 0x18, 0x71, // hactive=1920, hblank=280
            0x1c, 0x16, 0x20, // vactive=540 (field), vblank=22 (field)
            0x58, 0x2c, // hsync_off=88, hsync_w=44
            0x25, 0x00, // vsync_off=2, vsync_w=5
            0x0f, 0x28, 0x21, 0x00, 0x00, 0x9e, // interlaced | digital separate +H +V
        ];
        let m1080i = parse_dtd(&dtd_1080i, 530, 300, false).expect("1080i DTD");
        assert_eq!(m1080i.hdisplay, 1920);
        assert_eq!(m1080i.vdisplay, 1080);
        assert_eq!(m1080i.vtotal, 1125);
        assert_eq!(m1080i.refresh_mhz, 60_000);
        assert_ne!(m1080i.flags & MODE_FLAG_INTERLACE, 0);

        // 3. CTA-861 Video Data Block VIC-only 4K60 (VIC 97) enumerates even when base block has 1080p60.
        let mut edid = [0u8; 256];
        edid[..128].copy_from_slice(&virtual_edid());
        edid[126] = 1; // 1 extension block
        let mut sum: u8 = 0;
        for b in &edid[..127] {
            sum = sum.wrapping_add(*b);
        }
        edid[127] = 0u8.wrapping_sub(sum);
        // CTA extension block with Video Data Block containing VIC 97 (3840x2160@60Hz).
        edid[128] = 0x02; // CTA tag
        edid[129] = 0x03; // rev 3
        edid[130] = 6; // DTDs start at byte 6
        edid[131] = 0x00;
        edid[132] = (2 << 5) | 1; // Video Data Block, length 1
        edid[133] = 97; // VIC 97 = 3840x2160@60
        let mut esum: u8 = 0;
        for b in &edid[128..255] {
            esum = esum.wrapping_add(*b);
        }
        edid[255] = 0u8.wrapping_sub(esum);

        let mut found_4k = false;
        let mut idx = 0u32;
        let mut mode = NvkmsModeTiming::default();
        while validate_mode_index_from_edid(&edid, idx, &mut mode) == 0 && idx < 32 {
            if mode.hdisplay == 3840 && mode.vdisplay == 2160 && mode.pixel_clock_khz == 593_410 {
                found_4k = true;
            }
            idx += 1;
        }
        assert!(found_4k, "CTA VIC-only 4K60 must be enumerated");
    }

    #[test]
    fn cta_2160p_video_codes_enumerate_valid_rasters() {
        let mut edid = [0u8; 256];
        edid[..128].copy_from_slice(&virtual_edid());
        edid[126] = 1;
        edid[127] = edid[127].wrapping_sub(1);
        edid[128..133].copy_from_slice(&[2, 3, 6, 0, 0x41]);
        for (rate, stock_clock_and_rate, (total, wide_sync, cinema_sync), [wide, cinema, ultra]) in [
            (24, (296_700, 23_976), (5500, 5116, 5116), [93, 98, 103]),
            (25, (297_000, 25_000), (5280, 4896, 5064), [94, 99, 104]),
            (30, (296_700, 29_970), (4400, 4016, 4184), [95, 100, 105]),
            (48, (593_380, 47_950), (5500, 5116, 5116), [114, 115, 116]),
            (50, (594_000, 50_000), (5280, 4896, 5064), [96, 101, 106]),
            (60, (593_410, 59_940), (4400, 4016, 4184), [97, 102, 107]),
            (
                100,
                (1_188_000, 100_000),
                (5280, 4896, 4896),
                [117, 218, 119],
            ),
            (
                120,
                (1_186_810, 119_880),
                (4400, 4016, 4184),
                [118, 219, 120],
            ),
        ] {
            for (vic, width, sync) in [
                (wide, 3840, wide_sync),
                (cinema, 4096, cinema_sync),
                (ultra, 3840, wide_sync),
            ] {
                edid[133] = vic;
                edid[255] = edid[128..255]
                    .iter()
                    .fold(0u8, |sum, &b| sum.wrapping_sub(b));
                let mut mode = NvkmsModeTiming::default();
                assert_eq!(validate_mode_index_from_edid(&edid, 1, &mut mode), 0);
                assert_eq!(
                    (mode.hdisplay, mode.hsync_start, mode.hsync_end, mode.htotal),
                    (width, sync, sync + 88, total),
                    "VIC {vic}"
                );
                assert_eq!(
                    (mode.vdisplay, mode.vsync_start, mode.vsync_end, mode.vtotal),
                    (2160, 2168, 2178, 2250)
                );
                assert_eq!(mode.flags, MODE_FLAG_PHSYNC | MODE_FLAG_PVSYNC);
                let integer_clock_and_rate = (total * 2250 * rate / 1000, rate * 1000);
                assert!(
                    [integer_clock_and_rate, stock_clock_and_rate]
                        .contains(&(mode.pixel_clock_khz, mode.refresh_mhz)),
                    "VIC {vic}"
                );
                assert_eq!(
                    validate_mode_timing(
                        &mode,
                        MAX_DISPLAY_WIDTH,
                        MAX_DISPLAY_HEIGHT,
                        MAX_PIXEL_CLOCK_KHZ
                    ),
                    Ok(())
                );
            }
        }
    }

    fn with_cta_data(mut edid: std::vec::Vec<u8>, data: &[u8]) -> std::vec::Vec<u8> {
        let base = &mut edid.as_chunks_mut::<128>().0[0];
        base[126] += 1;
        update_block_checksum(base);
        let mut ext = [0u8; 128];
        let end = 4 + data.len();
        ext[..4].copy_from_slice(&[2, 3, end as u8, 0]);
        ext[4..end].copy_from_slice(data);
        update_block_checksum(&mut ext);
        edid.extend_from_slice(&ext);
        edid
    }

    #[test]
    fn hdmi_vendor_codes_select_the_four_4k_timings() {
        // HDMI LLC block from the v4l-utils LG OLED C9 HDMI capture.
        let data = [
            0x6e, 3, 0x0c, 0, 0x10, 0, 0xb8, 0x3c, 0x20, 0, 0x80, 1, 2, 3, 4,
        ];
        let edid = with_cta_data(established_edid([0; 3]).to_vec(), &data);
        let mut mode = NvkmsModeTiming::default();
        for (index, clock, rate, h) in [
            (0, 297_000, 24_000, [4096, 5116, 5204, 5500]),
            (1, 296_700, 23_976, [3840, 5116, 5204, 5500]),
            (2, 297_000, 25_000, [3840, 4896, 4984, 5280]),
            (3, 296_700, 29_970, [3840, 4016, 4104, 4400]),
        ] {
            assert_eq!(validate_mode_index_from_edid(&edid, index, &mut mode), 0);
            assert_eq!((mode.pixel_clock_khz, mode.refresh_mhz), (clock, rate));
            assert_eq!(
                [mode.hdisplay, mode.hsync_start, mode.hsync_end, mode.htotal],
                h
            );
            assert_eq!(
                [mode.vdisplay, mode.vsync_start, mode.vsync_end, mode.vtotal],
                [2160, 2168, 2178, 2250]
            );
            assert_eq!(mode.flags, MODE_FLAG_PHSYNC | MODE_FLAG_PVSYNC);
            assert_eq!(
                (mode.source, mode.preferred, mode.image_size_mm),
                (MODE_SOURCE_EDID, 0, [0; 2])
            );
        }
        // A 60 Hz-only validation request rejects all four vendor modes.
        // Its previous VESA choices must still be reachable after them.
        for (i, fallback) in FALLBACK_MODES.iter().enumerate() {
            assert_eq!(
                validate_mode_index_from_edid(&edid, 4 + i as u32, &mut mode),
                0
            );
            assert_eq!(&mode, fallback);
        }
        assert_eq!(validate_mode_index_from_edid(&edid, 9, &mut mode), 1);
    }

    #[test]
    fn hdmi_vendor_codes_do_not_add_fallbacks_to_an_ordinary_mode_list() {
        let data = [0x6b, 3, 0x0c, 0, 0x10, 0, 0, 0x3c, 0x20, 0, 0x20, 1];
        // Established 640x480 at 60 Hz also uses a raster from FALLBACK_MODES.
        let edid = with_cta_data(established_edid([0x20, 0, 0]).to_vec(), &data);
        let mut mode = NvkmsModeTiming::default();
        for (index, width) in [(0, 640), (1, 3840)] {
            assert_eq!(validate_mode_index_from_edid(&edid, index, &mut mode), 0);
            assert_eq!((mode.hdisplay, mode.source), (width, MODE_SOURCE_EDID));
        }
        assert_eq!(validate_mode_index_from_edid(&edid, 2, &mut mode), 1);
    }

    #[test]
    fn hdmi_vendor_modes_follow_existing_indices_and_skip_duplicates() {
        let prefix = many_detailed_timings_edid();
        let video = [0x44, 95, 94, 93, 98];
        let old = with_cta_data(prefix.to_vec(), &video);
        // Both latency pairs precede the video list. VIC 4 repeats, VIC 5 is reserved.
        let vendor = [
            0x74, 3, 0x0c, 0, 0x20, 0, 0, 0x3c, 0xe0, 1, 2, 3, 4, 0, 0xc0, 1, 2, 3, 4, 4, 5,
        ];
        let edid = with_cta_data(old.clone(), &vendor);
        let mut mode = NvkmsModeTiming::default();
        let mut previous = NvkmsModeTiming::default();
        let mut index = 0;
        while validate_mode_index_from_edid(&old, index, &mut previous) == 0 {
            assert_eq!(validate_mode_index_from_edid(&edid, index, &mut mode), 0);
            assert_eq!(mode, previous);
            index += 1;
        }
        assert!(index > MODE_BATCH as u32);
        assert_eq!(validate_mode_index_from_edid(&edid, index, &mut mode), 0);
        // HDMI VIC 4 is integer 24 Hz, distinct from CTA VIC 98 at 23.976 Hz.
        assert_eq!((mode.hdisplay, mode.refresh_mhz), (4096, 24_000));
        assert_eq!(
            validate_mode_index_from_edid(&edid, index + 1, &mut mode),
            1
        );
    }

    #[test]
    fn hdmi_vendor_duplicate_retains_the_preferred_dtd_and_image_size() {
        let mut base = established_edid([0; 3]);
        base[19] = 4;
        // HDMI VIC 1 as a 3840x2160 DTD at 296.700 MHz with a 600x334 mm image.
        base[54..72].copy_from_slice(&[
            0xe6, 0x73, 0, 0x30, 0xf2, 0x70, 0x5a, 0x80, 0xb0, 0x58, 0x8a, 0, 0x58, 0x4e, 0x21, 0,
            0, 0x1e,
        ]);
        let data = [0x6d, 3, 0x0c, 0, 0x10, 0, 0, 0x3c, 0x20, 0, 0x60, 1, 2, 1];
        let edid = with_cta_data(base.to_vec(), &data);
        let mut mode = NvkmsModeTiming::default();
        assert_eq!(validate_mode_index_from_edid(&edid, 0, &mut mode), 0);
        assert_eq!((mode.refresh_mhz, mode.preferred), (29_970, 1));
        assert_eq!(mode.image_size_mm, [600, 334]);
        assert_eq!(validate_mode_index_from_edid(&edid, 1, &mut mode), 0);
        assert_eq!((mode.refresh_mhz, mode.preferred), (25_000, 0));
        assert_eq!(validate_mode_index_from_edid(&edid, 2, &mut mode), 1);
    }

    #[test]
    fn hdmi_vendor_codes_stay_within_the_declared_video_list() {
        let base = established_edid([0; 3]);
        let mut mode = NvkmsModeTiming::default();
        // One latency pair, one VIC and two bytes of trailing 3D data.
        let valid = [
            0x6f, 3, 0x0c, 0, 0x10, 0, 0, 0x3c, 0xa0, 1, 2, 0x80, 0x22, 3, 1, 4,
        ];
        let edid = with_cta_data(base.to_vec(), &valid);
        assert_eq!(validate_mode_index_from_edid(&edid, 0, &mut mode), 0);
        assert_eq!((mode.hdisplay, mode.refresh_mhz), (3840, 23_976));
        assert_eq!(validate_mode_index_from_edid(&edid, 1, &mut mode), 0);
        assert_eq!(mode, FALLBACK_MODES[0]);
        for (byte, value) in [
            (0, 0x70),  // Vendor block extends past the start of the DTDs.
            (1, 0x04),  // Unrelated OUI.
            (8, 0x80),  // HDMI video absent.
            (12, 0x02), // Only 3D data.
            (12, 0x80), // Four VICs requested, only three bytes left.
            (13, 0x83), // HDMI VICs have no native bit.
        ] {
            let mut data = valid;
            data[byte] = value;
            let edid = with_cta_data(base.to_vec(), &data);
            assert_eq!(validate_mode_index_from_edid(&edid, 0, &mut mode), 0);
            assert_eq!(mode.source, MODE_SOURCE_VESA, "byte {byte}");
        }
    }

    #[test]
    fn standard_timing_aspect_zero_depends_on_edid_revision() {
        let mut edid = [0u8; 128];
        edid[..8].copy_from_slice(&[0x00, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0x00]);
        edid[18] = 1;
        edid[38..54].fill(0x01);
        edid[38] = 0x81; // 1280 horizontal pixels
        let mut mode = NvkmsModeTiming::default();
        for (revision, aspect, height) in [
            (2, 0x00, 1280),
            (3, 0x00, 800),
            (4, 0x00, 800),
            (2, 0x40, 960),
        ] {
            edid[19] = revision;
            edid[39] = aspect; // 60 Hz
            edid[127] = edid[..127].iter().fold(0u8, |sum, &b| sum.wrapping_sub(b));
            assert_eq!(validate_mode_index_from_edid(&edid, 0, &mut mode), 0);
            assert_eq!((mode.hdisplay, mode.vdisplay), (1280, height));
        }
    }

    #[test]
    fn additional_standard_timings_follow_the_base_entries() {
        let mut edid = virtual_edid();
        edid[35..37].copy_from_slice(&[0x2f, 0xdf]); // All twelve supported established timings.
        for (index, pair) in edid[38..54].as_chunks_mut::<2>().0.iter_mut().enumerate() {
            pair.copy_from_slice(&[0x81, 0xc0 + index as u8]); // 1280x720, 60..67 Hz
        }
        let descriptor = &mut edid[108..126];
        descriptor[..5].copy_from_slice(&[0, 0, 0, 0xfa, 0]);
        for (index, pair) in descriptor[5..17]
            .as_chunks_mut::<2>()
            .0
            .iter_mut()
            .enumerate()
        {
            pair.copy_from_slice(&[0x81, 0xc8 + index as u8]); // 68..73 Hz
        }
        descriptor[17] = 0x0a;
        update_block_checksum(&mut edid);
        let mut mode = NvkmsModeTiming::default();
        for index in 1..=14 {
            assert_eq!(validate_mode_index_from_edid(&edid, index, &mut mode), 0);
            assert_eq!(
                (mode.hdisplay, mode.vdisplay, mode.preferred),
                (1280, 720, 0)
            );
            assert_eq!((mode.refresh_mhz + 500) / 1000, 59 + index);
        }
        // The final established timing lies beyond the base-only bound of 24.
        assert_eq!(validate_mode_index_from_edid(&edid, 26, &mut mode), 0);
        assert_eq!((mode.hdisplay, mode.vdisplay), (1280, 1024));
        assert_eq!(validate_mode_index_from_edid(&edid, 27, &mut mode), 1);
        // A duplicate and an unused pair neither add modes nor truncate later entries.
        edid[113..117].copy_from_slice(&[0x81, 0xc0, 0x01, 0x01]);
        update_block_checksum(&mut edid);
        assert_eq!(validate_mode_index_from_edid(&edid, 9, &mut mode), 0);
        assert_eq!((mode.refresh_mhz + 500) / 1000, 70);
        assert_eq!(validate_mode_index_from_edid(&edid, 25, &mut mode), 1);
    }

    #[test]
    fn overflow_fingerprints_retain_the_pixel_clock_check() {
        let keys = [7, 7];
        let clocks = [40_000, 65_000];
        assert!(batch_contains(&keys, &[], 7, 72_000));
        assert!(batch_contains(&keys, &clocks, 7, 65_000));
        assert!(!batch_contains(&keys, &clocks, 7, 72_000));
    }

    #[test]
    fn repeated_vics_are_decoded_once_across_cta_blocks() {
        let mut base = virtual_edid();
        base[35..126].fill(0);
        base[126] = 2;
        update_block_checksum(&mut base);
        let mut extensions = [[0u8; 128]; 2];
        for (block, vic) in extensions.iter_mut().zip([16, 0x90]) {
            block[..6].copy_from_slice(&[2, 3, 6, 0, 0x41, vic]);
            update_block_checksum(block);
        }
        let edid = EdidTimings {
            base: &base,
            extensions: &extensions,
        };
        let mut offered = 0;
        edid.visit(|mode| {
            assert_eq!((mode.hdisplay, mode.vdisplay), (1920, 1080));
            offered += 1;
            false
        });
        assert_eq!(offered, 1);
    }

    fn many_detailed_timings_edid() -> [u8; 9 * 128] {
        let mut edid = [0u8; 9 * 128];
        let (base, extensions) = edid.split_at_mut(128);
        base.copy_from_slice(&virtual_edid());
        base[12..16].fill(0);
        base[35..38].copy_from_slice(&[0x21, 0, 0]); // Established 800x600 and 640x480.
        base[38..54].fill(1);
        // 800x600 twice, followed by 1024x768, all at 60 Hz.
        base[108..126].copy_from_slice(&[
            0, 0, 0, 0xfa, 0, 0x45, 0x40, 0x45, 0x40, 0x61, 0x40, 1, 1, 1, 1, 1, 1, 0x0a,
        ]);
        base[126] = 8;
        for (i, ext) in extensions.as_chunks_mut::<128>().0.iter_mut().enumerate() {
            // VIC 16, Video Capability and sRGB Colorimetry in the first CTA block.
            let data: &[u8] = if i == 0 {
                &[0x41, 16, 0xe2, 0, 0x4a, 0xe3, 5, 0, 0x20]
            } else {
                &[]
            };
            let start = 4 + data.len();
            ext[..4].copy_from_slice(&[2, 3, start as u8, 0x81]);
            ext[4..start].copy_from_slice(data);
            let (dtds, _) = ext[start..127].as_chunks_mut::<18>();
            for (j, dtd) in dtds.iter_mut().enumerate() {
                dtd.copy_from_slice(&base[54..72]);
                let clock = 15_000 + (6 * i + j) as u16 * 200;
                dtd[..2].copy_from_slice(&clock.to_le_bytes());
            }
        }
        for block in edid.as_chunks_mut::<128>().0 {
            update_block_checksum(block);
        }
        edid
    }

    #[test]
    fn short_and_detailed_timings_with_different_reported_rates_both_enumerate() {
        // VIC 4 reports the table rate; the DTD derives its rate from the same
        // 74.180 MHz clock and 1650 x 750 totals. Mode validation uses that rate.
        let dtd = [
            0xfa, 0x1c, 0x00, 0x72, 0x51, 0xd0, 0x1e, 0x20, 0x6e, 0x28, 0x55, 0x00, 0, 0, 0, 0, 0,
            0x1e,
        ];
        let mut cta = [0u8; 128];
        cta[..6].copy_from_slice(&[2, 3, 6, 0, 0x41, 4]);
        cta[6..24].copy_from_slice(&dtd);
        cta[24..42].copy_from_slice(&dtd);
        update_block_checksum(&mut cta);

        let prefix = many_detailed_timings_edid();
        for (prefix_blocks, first) in [(9, 50), (1, 1)] {
            let mut edid = prefix[..prefix_blocks * 128].to_vec();
            let base = &mut edid.as_chunks_mut::<128>().0[0];
            base[126] = prefix_blocks as u8;
            update_block_checksum(base);
            edid.extend_from_slice(&cta);

            let mut mode = NvkmsModeTiming::default();
            for (index, rate) in [(first, 59_940), (first + 1, 59_943)] {
                assert_eq!(validate_mode_index_from_edid(&edid, index, &mut mode), 0);
                assert_eq!((mode.pixel_clock_khz, mode.refresh_mhz), (74_180, rate));
            }
            // The identical second DTD contributes no extra index.
            assert_eq!(
                validate_mode_index_from_edid(&edid, first + 2, &mut mode),
                0
            );
            assert_eq!(mode.pixel_clock_khz, 40_000);
        }
    }

    #[test]
    fn repeated_standard_timings_after_many_detailed_modes_enumerate_once() {
        let edid = many_detailed_timings_edid();
        // The base DTD, VIC and 48 CTA DTDs precede the additional timings.
        // The last established VGA timing must remain reachable after both duplicates.
        let mut mode = NvkmsModeTiming::default();
        for (index, clock, preferred) in [
            (0, 148_500, 1),
            (49, 244_000, 0),
            (50, 40_000, 0),
            (51, 65_000, 0),
            (52, 25_175, 0),
        ] {
            TIMING_VISITS.set(0);
            assert_eq!(validate_mode_index_from_edid(&edid, index, &mut mode), 0);
            assert!(
                TIMING_VISITS.get() <= 2,
                "index {index} took {} passes",
                TIMING_VISITS.get()
            );
            assert_eq!(
                (mode.pixel_clock_khz, mode.preferred),
                (clock, preferred),
                "index {index}"
            );
        }
        let last = mode;
        TIMING_VISITS.set(0);
        assert_eq!(validate_mode_index_from_edid(&edid, 53, &mut mode), 1);
        assert!(
            TIMING_VISITS.get() <= 2,
            "end-of-list took {} passes",
            TIMING_VISITS.get()
        );
        assert_eq!(mode, last);

        // The same monitor crosses a third pass with a 24-entry batch.
        let (blocks, _) = edid.as_chunks::<128>();
        let timings = EdidTimings {
            base: &blocks[0],
            extensions: &blocks[1..],
        };
        let mut duplicates = [0; MAX_OFFERS.div_ceil(64)];
        let mut clocks = [0; 24];
        let mut third = NvkmsModeTiming::default();
        TIMING_VISITS.set(0);
        assert_eq!(
            timings.select::<24, _>(52, &mut third, &mut duplicates, &mut clocks),
            53
        );
        assert_eq!(third, last);
        assert_eq!(TIMING_VISITS.get(), 3);
    }

    #[test]
    fn standard_and_established_vga_keep_their_distinct_rasters() {
        let mut edid = [0u8; 128];
        edid[..8].copy_from_slice(&[0x00, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0x00]);
        edid[18..20].copy_from_slice(&[1, 4]);
        edid[35] = 0x20; // Established 640x480 at 60 Hz
        edid[38..54].fill(0x01);
        edid[38..40].copy_from_slice(&[0x31, 0x40]); // Standard 640x480 at 60 Hz
        edid[127] = edid[..127].iter().fold(0u8, |sum, &b| sum.wrapping_sub(b));

        let mut mode = NvkmsModeTiming::default();
        for (index, clock, hstart, hend, vstart, vend, refresh) in [
            (0, 25_180, 648, 744, 482, 484, 59_952),
            (1, 25_175, 656, 752, 490, 492, 59_940),
        ] {
            assert_eq!(validate_mode_index_from_edid(&edid, index, &mut mode), 0);
            assert_eq!((mode.hdisplay, mode.vdisplay), (640, 480));
            assert_eq!((mode.htotal, mode.vtotal), (800, 525));
            assert_eq!(mode.flags, MODE_FLAG_NHSYNC | MODE_FLAG_NVSYNC);
            assert_eq!(
                (
                    mode.pixel_clock_khz,
                    mode.hsync_start,
                    mode.hsync_end,
                    mode.vsync_start,
                    mode.vsync_end,
                    mode.refresh_mhz
                ),
                (clock, hstart, hend, vstart, vend, refresh)
            );
        }
        assert_eq!(validate_mode_index_from_edid(&edid, 2, &mut mode), 1);
    }

    #[test]
    fn established_vga_72_keeps_its_rate_alongside_the_standard_timing() {
        let mut edid = established_edid([0x08, 0, 0]);
        edid[38..40].copy_from_slice(&[0x31, 0x4c]); // Also request 640x480 at 72 Hz via DMT.
        update_block_checksum(&mut edid);

        let mut standard = NvkmsModeTiming::default();
        let mut established = NvkmsModeTiming::default();
        assert_eq!(validate_mode_index_from_edid(&edid, 0, &mut standard), 0);
        assert_eq!(validate_mode_index_from_edid(&edid, 1, &mut established), 0);
        assert_eq!(standard.refresh_mhz, 72_809);
        assert_eq!(established.refresh_mhz, 72_000);
        // Both replies have the same raster, including the border-free sync positions.
        assert_eq!([established.hsync_start, established.hsync_end], [656, 696]);
        assert_eq!([established.vsync_start, established.vsync_end], [481, 484]);
        established.refresh_mhz = standard.refresh_mhz;
        assert_eq!(established, standard);
        assert_eq!(validate_mode_index_from_edid(&edid, 2, &mut established), 1);
    }

    #[test]
    fn standard_timings_use_dmt_then_the_edid_revisions_timing_formula() {
        let mut edid = established_edid([0; 3]);
        let mut mode = NvkmsModeTiming::default();
        let np = MODE_FLAG_NHSYNC | MODE_FLAG_PVSYNC;
        let pn = MODE_FLAG_PHSYNC | MODE_FLAG_NVSYNC;
        // LG 32UD99-W HDMI and DP both advertise 1152x864 at 60 Hz. The
        // different EDID revisions select GTF and CVT respectively.
        for (revision, pair, clock, rate, h, v, flags) in [
            (
                3,
                [0x71, 0x40],
                81_620,
                59_997,
                [1152, 1216, 1336, 1520],
                [864, 865, 868, 895],
                np,
            ),
            (
                4,
                [0x71, 0x40],
                81_750,
                59_959,
                [1152, 1216, 1336, 1520],
                [864, 867, 871, 897],
                np,
            ),
            // NVKMS has two fixed VGA-compatible 640x400 standard timings.
            (
                4,
                [0x31, 0x00],
                25_180,
                59_952,
                [640, 656, 752, 800],
                [400, 450, 452, 525],
                MODE_FLAG_NHSYNC | MODE_FLAG_NVSYNC,
            ),
            (
                3,
                [0x31, 0x0a],
                25_180,
                70_100,
                [640, 656, 752, 800],
                [400, 412, 414, 449],
                pn,
            ),
            (
                4,
                [0x31, 0x4c],
                31_500,
                72_809,
                [640, 656, 696, 832],
                [480, 481, 484, 520],
                MODE_FLAG_NHSYNC | MODE_FLAG_NVSYNC,
            ),
            // AOC C24G1 advertises DMT 0Dh as an ordinary two-byte timing.
            (
                3,
                [0x45, 0x7c],
                73_250,
                119_972,
                [800, 848, 880, 960],
                [600, 603, 607, 636],
                pn,
            ),
            (
                4,
                [0x45, 0x7c],
                73_250,
                119_972,
                [800, 848, 880, 960],
                [600, 603, 607, 636],
                pn,
            ),
        ] {
            edid[19] = revision;
            edid[38..40].copy_from_slice(&pair);
            update_block_checksum(&mut edid);
            assert_eq!(validate_mode_index_from_edid(&edid, 0, &mut mode), 0);
            assert_eq!((mode.pixel_clock_khz, mode.refresh_mhz), (clock, rate));
            assert_eq!(
                [mode.hdisplay, mode.hsync_start, mode.hsync_end, mode.htotal],
                h
            );
            assert_eq!(
                [mode.vdisplay, mode.vsync_start, mode.vsync_end, mode.vtotal],
                v
            );
            assert_eq!(mode.flags, flags);
            assert_eq!(validate_mode_index_from_edid(&edid, 1, &mut mode), 1);
        }
    }

    #[test]
    fn standard_timing_uses_the_assigned_dmt_raster() {
        let mut edid = virtual_edid();
        edid[35..126].fill(0);
        edid[38..40].copy_from_slice(&[0x81, 0x8f]); // DMT 0x24
        edid[127] = edid[..127].iter().fold(0u8, |sum, &b| sum.wrapping_sub(b));
        let mut mode = NvkmsModeTiming::default();
        assert_eq!(validate_mode_index_from_edid(&edid, 0, &mut mode), 0);
        assert_eq!(mode.pixel_clock_khz, 135_000);
        assert_eq!(
            [mode.hdisplay, mode.hsync_start, mode.hsync_end, mode.htotal],
            [1280, 1296, 1440, 1688]
        );
        assert_eq!(
            [mode.vdisplay, mode.vsync_start, mode.vsync_end, mode.vtotal],
            [1024, 1025, 1028, 1066]
        );
        assert_eq!(mode.flags, MODE_FLAG_PHSYNC | MODE_FLAG_PVSYNC);
        assert_eq!(validate_mode_index_from_edid(&edid, 1, &mut mode), 1);

        // The DMT 0x10 standard code and established bit describe one identical mode.
        edid[38..40].copy_from_slice(&[0x61, 0x40]);
        edid[36] = 0x08;
        edid[127] = edid[..127].iter().fold(0u8, |sum, &b| sum.wrapping_sub(b));
        assert_eq!(validate_mode_index_from_edid(&edid, 0, &mut mode), 0);
        assert_eq!(mode.pixel_clock_khz, 65_000);
        assert_eq!(validate_mode_index_from_edid(&edid, 1, &mut mode), 1);
    }
}
