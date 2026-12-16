//! Turing (TU10x / TU11x) values of the kernel side of a GPU run by GSP-RM where they differ from the RTX 3090 the
//! split-RM path (`kernel/ga10x*.rs`) was written against. Mirrors NVIDIA's open 580.178.04 RM:
//!
//!  - the engines the kernel side exposes (`kceUpdateClassDB_KERNEL`, `kernel_ce.c:618-657`: the copy engines GSP-RM
//!    reports stubbed leave the class DB; `gpuUpdateEngineTable_IMPL`, `gpu.c:4891`: an engine without a class is
//!    not listed). A TU116 has five copy engines (COPY0..COPY4, `gpuGetEngClassDescriptorList_TU116`:
//!    `TURING_DMA_COPY_A` on CE0..CE4) and no SEC2 class (an AD10x has one: see `ExposurePolicy`).

/// `NV2080_ENGINE_TYPE_SEC2`.
const ENGINE_SEC2: u32 = 0x26;
/// `NV2080_ENGINE_TYPE_COPY0` and the copy engines of `NV2080_ENGINE_TYPE_COPY_SIZE`.
const ENGINE_COPY0: u32 = 9;
const ENGINE_COPIES: u32 = 10;

/// Existing engine advertisement policy, selected by the runtime's
/// verified class database mode. No inferred engine availability.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ExposurePolicy {
    LegacySplit,
    /// Every engine of the caps with a class, but the copy engines in
    /// `NV2080_CTRL_CE_UPDATE_CLASS_DB_PARAMS.stubbedCeMask`; SEC2 only when the chip's class table has a SEC2 class
    /// (`sec2_class`: none on a TU116 [S]; 0xb6b9 / 0x95a1 on an AD10x [O], whose stock GET_ENGINES_V2 lists 0x26).
    ClassDatabase {
        stubbed_ce_mask: u32,
        sec2_class: bool,
    },
}

/// One immutable view of the reported topology for a control reply.
/// Never cache it across changes to the device's reported capabilities.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ExposedEngines([u32; 3]);

const COPY_MASK: u32 = (1 << ENGINE_COPIES) - 1;

impl ExposedEngines {
    pub const fn from_report(caps: &[u32; 3], policy: ExposurePolicy) -> Self {
        let (removed, sec2) = match policy {
            ExposurePolicy::LegacySplit => (1 << 0xd, false),
            ExposurePolicy::ClassDatabase {
                stubbed_ce_mask,
                sec2_class,
            } => ((stubbed_ce_mask & COPY_MASK) << ENGINE_COPY0, sec2_class),
        };
        let sec2_removed = if sec2 { 0 } else { 1 << (ENGINE_SEC2 - 32) };
        Self([caps[0] & !removed, caps[1] & !sec2_removed, caps[2]])
    }

    pub const fn contains(self, t: u32) -> bool {
        t < 96 && self.0[(t / 32) as usize] >> (t % 32) & 1 != 0
    }

    pub const fn copy_mask(self) -> u32 {
        (self.0[0] >> ENGINE_COPY0) & COPY_MASK
    }
}

/// Compatibility accessor for the original class-database path (no SEC2 class: a TU1xx).
pub const fn engine_exposed(caps: &[u32; 3], stubbed_ce_mask: u32, t: u32) -> bool {
    ExposedEngines::from_report(
        caps,
        ExposurePolicy::ClassDatabase {
            stubbed_ce_mask,
            sec2_class: false,
        },
    )
    .contains(t)
}

/// Compact an existing GET_ENGINES_V2 reply without rewriting its
/// unchanged prefix. Preserve firmware order, duplicates, and the unused
/// tail; truncate an overreported count to the actual available words.
pub fn filter_engine_list(engines: ExposedEngines, p: &mut [u8]) {
    let Some((header, body)) = p.split_first_chunk_mut::<4>() else {
        return;
    };
    let reported = u32::from_le_bytes(*header);
    let (entries, _) = body.as_chunks_mut::<4>();
    let n = (reported as usize).min(entries.len());
    let entries = &mut entries[..n];
    let mut k = 0;
    for i in 0..n {
        let entry = entries[i];
        if engines.contains(u32::from_le_bytes(entry)) {
            if k != i {
                entries[k] = entry;
            }
            k += 1;
        }
    }
    // Keep word-sized stores opaque to prevent a kernel memset libcall.
    for entry in &mut entries[k..] {
        *entry = core::hint::black_box([0; 4]);
    }
    if k as u32 != reported {
        *header = (k as u32).to_le_bytes();
    }
}

/// Shape the existing 136-byte CE caps reply. Only the ten representable
/// copy engines require policy decisions; clear the remaining 54 slots
/// with the kernel-safe zero helper. Preserve any bytes beyond the ABI.
pub fn filter_ce_caps(engines: ExposedEngines, assign_sysmem: bool, p: &mut [u8]) {
    if p.len() < 0x88 {
        return;
    }
    let mask = engines.copy_mask();
    let (mut present, mut rd, mut wr) = (0u64, None, None);
    for i in 0..ENGINE_COPIES as usize {
        if mask & (1 << i) == 0 {
            p[2 * i] = 0;
            p[2 * i + 1] = 0;
            continue;
        }
        if p[2 * i] == 0 && p[2 * i + 1] == 0 {
            continue;
        }
        present |= 1 << i;
        if p[2 * i] & 1 == 0 {
            if rd.is_none() {
                rd = Some(i);
            } else if wr.is_none() {
                wr = Some(i);
            }
        }
    }
    crate::le::idx::zero(&mut p[2 * ENGINE_COPIES as usize..0x80]);
    if assign_sysmem {
        if let Some(i) = rd {
            p[2 * i] |= 4;
        }
        if let Some(i) = wr.or(rd) {
            p[2 * i] |= 8;
        }
    }
    crate::le::idx::put_u64(p, 0x80, present);
}

/// `stubbedCeMask` with the copy engines of `engineCaps` that GSP-RM's device info table gave no runlist added
/// (`runlist_valid`: bit t for `RM_ENGINE_TYPE` t, COPY0..9 = 9..18 as `NV2080_ENGINE_TYPE`): a channel on such an
/// engine has no work-submit token (`kfifoGenerateWorkSubmitToken_TU102`, `kernel_fifo_tu102.c:108-113`: a channel
/// without a runlist is NV_ERR_INVALID_STATE), so the engine is not offered to clients.
pub const fn stubbed_without_runlist(
    stubbed_ce_mask: u32,
    caps: &[u32; 3],
    runlist_valid: u64,
) -> u32 {
    stubbed_ce_mask | (((caps[0] & !(runlist_valid as u32)) >> ENGINE_COPY0) & COPY_MASK)
}

/// Only reported, not already stubbed copy engines can change the
/// exclusion mask. Read exactly those flags, without touching unrelated
/// runlists or changing any existing (including reserved) mask bits.
pub fn stubbed_without_runlist_flags(
    stubbed_ce_mask: u32,
    caps: &[u32; 3],
    valid: &[bool; 64],
) -> u32 {
    stubbed_with_lookup(stubbed_ce_mask, caps, |t| valid[t])
}

#[inline]
fn stubbed_with_lookup(
    stubbed_ce_mask: u32,
    caps: &[u32; 3],
    mut has_runlist: impl FnMut(usize) -> bool,
) -> u32 {
    let mut result = stubbed_ce_mask;
    let mut pending = ((caps[0] >> ENGINE_COPY0) & COPY_MASK) & !stubbed_ce_mask;
    while pending != 0 {
        let i = pending.trailing_zeros();
        let bit = 1 << i;
        pending &= !bit;
        if !has_runlist((ENGINE_COPY0 + i) as usize) {
            result |= bit;
        }
    }
    result
}

/// The engine types of the stock GET_ENGINES_V2 reply [O] (`captures/gfx580/ad106m-engines-stock-580.json`, record
/// 182), checked like the class-list capture: command, status, length and count.
#[cfg(test)]
pub(crate) fn stock_ad106m_engines() -> [u32; 10] {
    let json = include_str!("../../../../captures/gfx580/ad106m-engines-stock-580.json");
    let rec = json.split_once("\"182\": {").expect("no record 182").1;
    let rec = &rec[..rec.find('}').expect("record 182 unterminated")];
    assert!(
        rec.contains("\"cmd\": \"0x20800170\""),
        "not GET_ENGINES_V2"
    );
    assert!(rec.contains("\"rc\": 0,"), "record 182 failed");
    let hex = rec.split_once("\"pout\": \"").expect("no pout").1;
    let hex = &hex[..hex.find('"').expect("pout unterminated")];
    assert!(
        hex.len() >= 2 * 4 * 11,
        "pout shorter than count + 10 engines"
    );
    let word = |i: usize| {
        (0..4).fold(0u32, |a, k| {
            a | u32::from_str_radix(&hex[8 * i + 2 * k..8 * i + 2 * k + 2], 16).expect("hex")
                << (8 * k)
        })
    };
    assert_eq!(word(0), 10);
    core::array::from_fn(|i| word(1 + i))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exposed_engines_of_the_gtx_1660_super() {
        // engineCaps[0] of the card as GSP-RM 580.178.04 reported it: GR0, COPY0..4, NVDEC0, NVENC0
        let caps = [0x0808_3e02u32, 0, 0];
        for t in [1u32, 9, 10, 11, 12, 13, 0x13, 0x1b] {
            assert!(engine_exposed(&caps, 0, t), "{t:#x}");
        }
        for t in [0u32, 2, 14, 0x26, 0x33, 95, 96, 200] {
            assert!(!engine_exposed(&caps, 0, t), "{t:#x}");
        }
        // COPY0, COPY1 and COPY4 stubbed: only COPY2 and COPY3 stay
        let stubbed = 0b1_0011;
        assert!(!engine_exposed(&caps, stubbed, 9));
        assert!(!engine_exposed(&caps, stubbed, 10));
        assert!(engine_exposed(&caps, stubbed, 11));
        assert!(engine_exposed(&caps, stubbed, 12));
        assert!(!engine_exposed(&caps, stubbed, 13));
        assert!(engine_exposed(&caps, stubbed, 1));
        // SEC2 in the caps is still not exposed
        assert!(!engine_exposed(&[0, 1 << 6, 0], 0, 0x26));
    }

    #[test]
    fn sec2_follows_the_class_table() {
        // AD106M [O]: with the SEC2 class, the exposed engines are exactly the stock reply, SEC2 (0x26) included
        let list = stock_ad106m_engines();
        let mut caps = [0u32; 3];
        for e in list {
            caps[(e / 32) as usize] |= 1 << (e % 32);
        }
        assert!(list.contains(&ENGINE_SEC2));
        let with = |caps: &[u32; 3], sec2_class| {
            ExposedEngines::from_report(
                caps,
                ExposurePolicy::ClassDatabase {
                    stubbed_ce_mask: 0,
                    sec2_class,
                },
            )
        };
        for t in 0..100u32 {
            assert_eq!(with(&caps, true).contains(t), list.contains(&t), "{t:#x}");
        }
        // without the class (TU116 [S], unverified chips) SEC2 alone goes
        assert!(!with(&caps, false).contains(0x26));
        assert!(with(&caps, false).contains(0x33));
        // the class does not conjure an engine the caps lack
        assert!(!with(&[0, 0, 0], true).contains(0x26));
    }

    #[test]
    fn copy_engines_without_a_runlist_are_not_exposed() {
        let caps = [0x0808_3e02u32, 0, 0];
        // every copy engine of the caps has a runlist: nothing added
        assert_eq!(stubbed_without_runlist(0, &caps, 0x3e02), 0);
        assert_eq!(stubbed_without_runlist(0b1_0000, &caps, 0x3e02), 0b1_0000);
        // only GR0, COPY2 and COPY3 with a runlist: COPY0, COPY1 and COPY4 go
        let m = stubbed_without_runlist(0, &caps, 1 << 1 | 1 << 11 | 1 << 12);
        assert_eq!(m, 0b1_0011);
        assert!(!engine_exposed(&caps, m, 9));
        assert!(engine_exposed(&caps, m, 11));
        assert!(engine_exposed(&caps, m, 1));
        // an engine that is not in the caps is not marked
        assert_eq!(
            stubbed_without_runlist(0, &[0x0000_0e02, 0, 0], 1 << 1),
            0b111
        );
    }

    #[test]
    fn exposure_matches_previous_rules_for_every_report_bit() {
        for seed in 0..96u32 {
            let mut caps = [0; 3];
            caps[(seed / 32) as usize] = 1 << (seed % 32);
            for policy in [
                ExposurePolicy::LegacySplit,
                ExposurePolicy::ClassDatabase {
                    stubbed_ce_mask: 0,
                    sec2_class: false,
                },
                ExposurePolicy::ClassDatabase {
                    stubbed_ce_mask: 0,
                    sec2_class: true,
                },
                ExposurePolicy::ClassDatabase {
                    stubbed_ce_mask: 0x555,
                    sec2_class: false,
                },
                ExposurePolicy::ClassDatabase {
                    stubbed_ce_mask: u32::MAX,
                    sec2_class: false,
                },
            ] {
                let actual = ExposedEngines::from_report(&caps, policy);
                for t in (0..100u32).chain([u32::MAX]) {
                    let old = t < 96
                        && match policy {
                            ExposurePolicy::LegacySplit => t != 0xd && t != 0x26,
                            ExposurePolicy::ClassDatabase {
                                stubbed_ce_mask,
                                sec2_class,
                            } => {
                                (sec2_class || t != 0x26)
                                    && !((9..19).contains(&t)
                                        && stubbed_ce_mask & (1 << (t - 9)) != 0)
                            }
                        }
                        && caps[(t / 32) as usize] & (1 << (t % 32)) != 0;
                    assert_eq!(actual.contains(t), old);
                }
            }
        }
    }

    #[test]
    fn all_copy_presence_and_runlist_combinations_match_reference() {
        for present in 0..1024u32 {
            let caps = [present << 9, 0, 0];
            for run in 0..1024u32 {
                let mut flags = [true; 64];
                for i in 0..10 {
                    flags[9 + i] = run & (1 << i) != 0;
                }
                let stubbed = 0xa5a5_0000 | ((present ^ run) & 0x155);
                let mut old = stubbed;
                for i in 0..10 {
                    if present & (1 << i) != 0 && !flags[9 + i] {
                        old |= 1 << i;
                    }
                }
                assert_eq!(stubbed_without_runlist_flags(stubbed, &caps, &flags), old);
                assert_eq!(
                    stubbed_without_runlist(stubbed, &caps, u64::from(run) << 9),
                    old
                );
            }
        }
    }

    #[test]
    fn only_relevant_copy_runlists_are_read() {
        for present in 0..1024u32 {
            for excluded in 0..1024u32 {
                let caps = [present << ENGINE_COPY0, u32::MAX, u32::MAX];
                let stubbed = 0xa5a5_0000 | excluded;
                let mut seen = 0u32;
                let mut calls = 0;
                let actual = stubbed_with_lookup(stubbed, &caps, |t| {
                    assert!((9..19).contains(&t));
                    let bit = 1 << (t - 9);
                    assert_eq!(seen & bit, 0);
                    seen |= bit;
                    calls += 1;
                    t % 2 == 0
                });
                let expected = (present & !excluded) & COPY_MASK;
                assert_eq!(seen, expected);
                assert_eq!(calls, expected.count_ones());
                assert_eq!(
                    actual,
                    stubbed_without_runlist(stubbed, &caps, 0x5555_5555_5555_5555)
                );
            }
        }
    }

    #[test]
    fn engine_list_compaction_matches_original_bytes() {
        use crate::le::idx;
        // Include every length near the inline reply, overreported counts,
        // unknown engines, duplicates, unaligned tails and mixed policies.
        for len in 0..=344usize {
            for count in [0, 1, 5, 16, 84, u32::MAX] {
                for seed in [0u32, 1, 7, 31, 95, 123] {
                    let mut old = [0xa5; 348];
                    if len >= 4 {
                        idx::put_u32(&mut old, 0, count);
                        for i in 0..(len - 4) / 4 {
                            let t = (seed + (i as u32 * 17)) % 101;
                            idx::put_u32(&mut old, 4 + i * 4, t);
                        }
                    }
                    for policy in [
                        ExposurePolicy::LegacySplit,
                        ExposurePolicy::ClassDatabase {
                            stubbed_ce_mask: 0x155,
                            sec2_class: false,
                        },
                    ] {
                        let engines =
                            ExposedEngines::from_report(&[0xffff_ffff, seed, 0xaaaa_aaaa], policy);
                        let mut expected = old;
                        let mut actual = old;
                        if len >= 4 {
                            let n = (count as usize).min((len - 4) / 4);
                            let mut k = 0;
                            for i in 0..n {
                                let t = idx::u32(&expected, 4 + 4 * i);
                                if engines.contains(t) {
                                    idx::put_u32(&mut expected, 4 + 4 * k, t);
                                    k += 1;
                                }
                            }
                            for i in k..n {
                                idx::put_u32(&mut expected, 4 + 4 * i, 0);
                            }
                            idx::put_u32(&mut expected, 0, k as u32);
                        }
                        filter_engine_list(engines, &mut actual[..len]);
                        assert_eq!(actual, expected, "len={len}, count={count}, seed={seed}");
                    }
                }
            }
        }
    }

    #[test]
    fn already_filtered_engine_list_and_duplicate_order_unchanged() {
        use crate::le::idx;
        let engines = ExposedEngines::from_report(
            &[u32::MAX, u32::MAX, u32::MAX],
            ExposurePolicy::LegacySplit,
        );
        let mut p = [0xa5; 29];
        idx::put_u32(&mut p, 0, 5);
        for (i, t) in [1, 9, 9, 32, 95].into_iter().enumerate() {
            idx::put_u32(&mut p, 4 + 4 * i, t);
        }
        let before = p;
        filter_engine_list(engines, &mut p);
        assert_eq!(p, before);
        idx::put_u32(&mut p, 12, 13);
        filter_engine_list(engines, &mut p);
        assert_eq!(idx::u32(&p, 0), 4);
        assert_eq!(idx::u32(&p, 12), 32);
        assert_eq!(idx::u32(&p, 16), 95);
        assert_eq!(idx::u32(&p, 20), 0);
        assert_eq!(&p[24..], &before[24..]);
    }

    #[test]
    fn caps_reply_is_byte_identical_and_preserves_tail() {
        for mask in 0..1024u32 {
            for policy in [
                ExposurePolicy::LegacySplit,
                ExposurePolicy::ClassDatabase {
                    stubbed_ce_mask: 0x155,
                    sec2_class: false,
                },
            ] {
                let caps = [mask << 9, u32::MAX, 0];
                let exposed = ExposedEngines::from_report(&caps, policy);
                for assign in [false, true] {
                    for pattern in 0..4u8 {
                        let mut a = [0xa5; 144];
                        for i in 0..64 {
                            a[2 * i] = match pattern {
                                0 => 0,
                                1 => 0xff,
                                2 => i as u8,
                                _ => 0x42,
                            };
                            a[2 * i + 1] = if pattern == 0 { 0 } else { 0x80 };
                        }
                        let mut b = a;
                        let (mut present, mut rd, mut wr) = (0u64, None, None);
                        for i in 0..64usize {
                            let eligible = i < 10
                                && (mask & (1 << i) != 0)
                                && match policy {
                                    ExposurePolicy::LegacySplit => i != 4,
                                    ExposurePolicy::ClassDatabase {
                                        stubbed_ce_mask, ..
                                    } => stubbed_ce_mask & (1 << i) == 0,
                                };
                            if !eligible {
                                a[2 * i] = 0;
                                a[2 * i + 1] = 0;
                                continue;
                            }
                            if a[2 * i] == 0 && a[2 * i + 1] == 0 {
                                continue;
                            }
                            present |= 1 << i;
                            if a[2 * i] & 1 == 0 {
                                if rd.is_none() {
                                    rd = Some(i);
                                } else if wr.is_none() {
                                    wr = Some(i);
                                }
                            }
                        }
                        if assign {
                            if let Some(i) = rd {
                                a[2 * i] |= 4;
                            }
                            if let Some(i) = wr.or(rd) {
                                a[2 * i] |= 8;
                            }
                        }
                        a[0x80..0x88].copy_from_slice(&present.to_le_bytes());
                        filter_ce_caps(exposed, assign, &mut b);
                        assert_eq!(a, b);
                    }
                }
            }
        }
        let mut short = [0xa5; 135];
        filter_ce_caps(
            ExposedEngines::from_report(&[u32::MAX; 3], ExposurePolicy::LegacySplit),
            true,
            &mut short,
        );
        assert_eq!(short, [0xa5; 135]);
    }

    #[test]
    fn single_async_ce_gets_both_sysmem_read_and_write() {
        // GB206 (RTX 5060 Ti) reports GR0, COPY0 (GRCE), COPY4 (single async CE), and stubbed COPY7.
        let engines = ExposedEngines::from_report(
            &[0x0809_2202, 0, 0],
            ExposurePolicy::ClassDatabase {
                stubbed_ce_mask: 0x80,
                // only the AD106 class list sets it (`class_list_580_boot`); this report has no SEC2 either
                sec2_class: false,
            },
        );
        let mut p = [0u8; 0x88];
        p[0] = 0x01; // COPY0 is GRCE (bit 0 set)
        p[8] = 0x42; // COPY4 is the sole async CE (bit 0 clear)
        p[14] = 0x42; // COPY7 is stubbed
        filter_ce_caps(engines, true, &mut p);
        assert_eq!(p[0], 0x01);
        assert_eq!(p[8], 0x42 | 0x04 | 0x08);
        assert_eq!(p[14], 0x00);
        assert_eq!(&p[0x80..0x88], &(0x11u64).to_le_bytes());
    }
}
