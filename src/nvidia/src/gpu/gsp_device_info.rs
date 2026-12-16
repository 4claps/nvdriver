//! Shared decoding of NV2080_CTRL_FIFO_GET_DEVICE_INFO_TABLE replies.
//!
//! Keep the historical split-RM owner view (64 engine slots, eight-bit
//! runlist IDs, last value wins). Report information lost by this projection;
//! the report is diagnostic, not a hardware compatibility or admission decision.
use super::kchan::DeviceInfoEngine;
use crate::le::get;

#[derive(Clone, Copy)]
pub struct PageLayout {
    pub stride: usize,
    pub entries_offset: usize,
    pub engine_offset: usize,
    pub runlist_offset: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PageSummary {
    pub reported: u32,
    pub consumed: u32,
    pub more: bool,
    pub missing_header_fields: u32,
    pub incomplete_entries: u32,
    pub outside_model: u32,
    pub wide_ids: u32,
    /// Includes values retained from an earlier page or owner observation.
    pub overwritten: u32,
}

/// Apply one returned page, preserving the existing count clamp, missing-field
/// defaults, eight-bit projection and last-wins behavior. Stride comes from the
/// selected firmware layout; never infer a new layout from reply contents.
pub fn apply_runlist_page(
    bytes: &[u8],
    layout: PageLayout,
    runlists: &mut [u8; 64],
    valid: &mut [bool; 64],
    engines: &mut [DeviceInfoEngine],
    count: &mut usize,
) -> PageSummary {
    let reported = get::u32(bytes, 4);
    let more = bytes.get(8).copied();
    let mut summary = PageSummary {
        reported: reported.unwrap_or(0),
        consumed: reported.unwrap_or(0).min(32),
        more: more.unwrap_or(0) != 0,
        missing_header_fields: u32::from(reported.is_none()) + u32::from(more.is_none()),
        incomplete_entries: 0,
        outside_model: 0,
        wide_ids: 0,
        overwritten: 0,
    };
    for i in 0..summary.consumed as usize {
        let entry = layout
            .stride
            .checked_mul(i)
            .and_then(|n| n.checked_add(layout.entries_offset));
        let engine = entry
            .and_then(|n| n.checked_add(layout.engine_offset))
            .and_then(|n| get::u32(bytes, n));
        let runlist = entry
            .and_then(|n| n.checked_add(layout.runlist_offset))
            .and_then(|n| get::u32(bytes, n));
        if engine.is_none() || runlist.is_none() {
            summary.incomplete_entries += 1;
        }
        let t = engine.unwrap_or(u32::MAX) as usize;
        let rl = runlist.unwrap_or(0);
        // Preserve the full-width upstream engine topology, including
        // entries outside the legacy projection and truncated defaults.
        if *count < engines.len() && layout.stride >= 36 {
            let tail = |offset| {
                entry
                    .and_then(|n| n.checked_add(layout.stride - offset))
                    .and_then(|n| get::u32(bytes, n))
                    .unwrap_or(0)
            };
            engines[*count] = DeviceInfoEngine {
                rm_engine_type: engine.unwrap_or(u32::MAX),
                runlist: rl,
                pbdma: [tail(36), tail(32)],
                num_pbdmas: tail(20),
            };
            *count += 1;
        }
        if t >= runlists.len() {
            if engine.is_some() {
                summary.outside_model += 1;
            }
            continue;
        }
        summary.wide_ids += u32::from(rl > u32::from(u8::MAX));
        summary.overwritten += u32::from(valid[t]);
        runlists[t] = rl as u8;
        valid[t] = true;
    }
    summary
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu::ga10x_gsp as fw;
    extern crate std;
    use std::vec;

    fn project(
        bytes: &[u8],
        stride: usize,
        map: &mut [u8; 64],
        valid: &mut [bool; 64],
    ) -> PageSummary {
        apply_runlist_page(
            bytes,
            PageLayout {
                stride,
                entries_offset: 12,
                engine_offset: 8,
                runlist_offset: 12,
            },
            map,
            valid,
            &mut [],
            &mut 0,
        )
    }

    #[test]
    fn selected_layout_preserves_full_topology_and_projection() {
        for (stride, eng, rl) in [(100, 8, 12), (104, 12, 16), (108, 16, 20)] {
            let mut bytes = vec![0; 12 + 2 * stride];
            fw::wr32(&mut bytes, 4, 2).unwrap();
            for (i, t, r) in [(0, 9, 0x123), (1, 90, 0x456)] {
                let e = 12 + i * stride;
                for (offset, value) in [
                    (eng, t),
                    (rl, r),
                    (stride - 36, 17),
                    (stride - 32, 19),
                    (stride - 20, 2),
                ] {
                    fw::wr32(&mut bytes, e + offset, value).unwrap();
                }
            }
            let mut map = [0; 64];
            let mut valid = [false; 64];
            let mut engines = [DeviceInfoEngine {
                rm_engine_type: 0,
                runlist: 0,
                pbdma: [0; 2],
                num_pbdmas: 0,
            }; 2];
            let mut count = 0;
            let page = apply_runlist_page(
                &bytes,
                PageLayout {
                    stride,
                    entries_offset: 12,
                    engine_offset: eng,
                    runlist_offset: rl,
                },
                &mut map,
                &mut valid,
                &mut engines,
                &mut count,
            );
            assert_eq!(count, 2);
            assert_eq!(page.outside_model, 1);
            assert_eq!(map[9], 0x23);
            assert!(valid[9]);
            assert_eq!(engines[0].runlist, 0x123);
            assert_eq!(engines[1].rm_engine_type, 90);
            assert_eq!(engines[1].runlist, 0x456);
            assert_eq!(engines[1].pbdma, [17, 19]);
            assert_eq!(engines[1].num_pbdmas, 2);
        }
    }

    // Direct transcription of the previous owner's page loop.
    fn old(bytes: &[u8], stride: usize, map: &mut [u8; 64], valid: &mut [bool; 64]) -> (u32, bool) {
        let n = fw::rd32(bytes, 4).unwrap_or(0).min(32);
        for i in 0..n as usize {
            let e = 12 + stride * i;
            let t = fw::rd32(bytes, e + 8).unwrap_or(u32::MAX) as usize;
            let rl = fw::rd32(bytes, e + 12).unwrap_or(0);
            if t < map.len() {
                map[t] = rl as u8;
                valid[t] = true;
            }
        }
        (n, fw::rd8(bytes, 8).unwrap_or(0) != 0)
    }

    #[test]
    fn matches_previous_projection_and_pagination() {
        for stride in [100, 104, 108] {
            for seed in 0..1024u32 {
                let mut bytes = vec![0; 12 + 32 * stride];
                fw::wr32(&mut bytes, 4, seed % 40).unwrap();
                bytes[8] = (seed % 3) as u8;
                for i in 0..32 {
                    let e = 12 + i * stride;
                    fw::wr32(
                        &mut bytes,
                        e + 8,
                        (seed.wrapping_mul(17) + i as u32 * 13) % 83,
                    )
                    .unwrap();
                    fw::wr32(
                        &mut bytes,
                        e + 12,
                        (seed.wrapping_mul(79) + i as u32 * 21) % 1024,
                    )
                    .unwrap();
                }
                let len = if seed % 4 == 0 {
                    seed as usize % bytes.len()
                } else {
                    bytes.len()
                };
                let mut a = [0x71; 64];
                let mut b = a;
                let mut av = core::array::from_fn(|i| (i as u32 + seed).is_multiple_of(3));
                let mut bv = av;
                let previous = old(&bytes[..len], stride, &mut a, &mut av);
                let result = project(&bytes[..len], stride, &mut b, &mut bv);
                assert_eq!((result.consumed, result.more), previous);
                assert_eq!(a, b);
                assert_eq!(av, bv);
            }
        }
    }

    #[test]
    fn describes_information_lost_by_legacy_projection() {
        let mut bytes = vec![0; 12 + 3 * 100 + 12];
        fw::wr32(&mut bytes, 4, 40).unwrap();
        bytes[8] = 1;
        for (i, t, rl) in [(0, 9, 2), (1, 9, 0x123), (2, 91, 8)] {
            fw::wr32(&mut bytes, 12 + i * 100 + 8, t).unwrap();
            fw::wr32(&mut bytes, 12 + i * 100 + 12, rl).unwrap();
        }
        fw::wr32(&mut bytes, 12 + 3 * 100 + 8, 10).unwrap();
        let mut map = [0; 64];
        let mut valid = [false; 64];
        let result = project(&bytes, 100, &mut map, &mut valid);
        assert_eq!(
            result,
            PageSummary {
                reported: 40,
                consumed: 32,
                more: true,
                missing_header_fields: 0,
                incomplete_entries: 29,
                outside_model: 1,
                wide_ids: 1,
                overwritten: 1,
            }
        );
        assert_eq!(map[9], 0x23);
        assert!(valid[9] && valid[10]);
        assert_eq!(map[10], 0); // Historical default retained.
        assert_eq!(
            project(&[], usize::MAX, &mut map, &mut valid).missing_header_fields,
            2
        );
    }
}
