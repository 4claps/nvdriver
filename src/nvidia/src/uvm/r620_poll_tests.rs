//! Tests of `r620_poll`: the poller's adaptive interval and its per-registration counts.
use super::r620_poll::*;

const MS: u64 = 1_000_000;
const US: u64 = 1_000;

#[test]
fn fetched_runs_again_at_once() {
    assert_eq!(next_poll(None, 5 * MS, true), NextPoll::Now);
    assert_eq!(next_poll(Some(0), 500 * MS, true), NextPoll::Now);
}

#[test]
fn empty_inside_window_is_short_and_after_it_a_jiffy() {
    let t = 10 * MS;
    assert_eq!(next_poll(Some(t), t, false), NextPoll::Short(SHORT_POLL_US));
    assert_eq!(
        next_poll(Some(t), t + ACTIVE_WINDOW_NS - 1, false),
        NextPoll::Short(SHORT_POLL_US)
    );
    assert_eq!(
        next_poll(Some(t), t + ACTIVE_WINDOW_NS, false),
        NextPoll::Jiffy
    );
    assert_eq!(next_poll(Some(t), t + 1000 * MS, false), NextPoll::Jiffy);
    // never active: idle polling keeps the jiffy delay
    assert_eq!(next_poll(None, t, false), NextPoll::Jiffy);
    // a clock that went back counts as no time passed
    assert_eq!(
        next_poll(Some(t), t - 1, false),
        NextPoll::Short(SHORT_POLL_US)
    );
}

#[test]
fn encode_round_trips_and_keeps_old_answers() {
    // the answers of the poller before the adaptive interval: 0 idle (a jiffy), 1 fetched (at once)
    assert_eq!(NextPoll::Jiffy.encode(), 0);
    assert_eq!(NextPoll::Now.encode(), 1);
    assert_eq!(NextPoll::Short(20).encode(), 0x8000_0014);
    for n in [
        NextPoll::Now,
        NextPoll::Jiffy,
        NextPoll::Short(0),
        NextPoll::Short(SHORT_POLL_US),
    ] {
        assert_eq!(NextPoll::decode(n.encode()), n);
    }
    // a microsecond count that would hit the flag is masked
    assert_eq!(NextPoll::Short(u32::MAX).encode(), u32::MAX);
    assert_eq!(NextPoll::decode(u32::MAX), NextPoll::Short(u32::MAX >> 1));
}

/// A fault front (fetch, fetch, empty, short re-polls, fetch again), then idle: the counts and waits of each kind.
#[test]
fn fault_front_then_idle() {
    let mut s = PollStats::EMPTY;
    let mut t = 100 * MS;
    // idle before the front: jiffy sleeps
    assert_eq!(s.after_pass(t, t + US, false), NextPoll::Jiffy);
    t += 2 * MS;
    // a front arrives after the jiffy sleep: waited from the previous pass's end to this pass's start
    assert_eq!(s.after_pass(t, t + 50 * US, true), NextPoll::Now);
    assert_eq!((s.found_after_jiffy, s.found_after_short), (1, 0));
    assert_eq!(s.max_wait_ns, 2 * MS - US);
    t += 50 * US;
    assert_eq!(s.after_pass(t, t + 40 * US, true), NextPoll::Now);
    // a pass straight after one that fetched waited for nothing
    assert_eq!(s.found_after_jiffy + s.found_after_short, 1);
    t += 40 * US;
    assert_eq!(
        s.after_pass(t, t + 2 * US, false),
        NextPoll::Short(SHORT_POLL_US)
    );
    t += 2 * US;
    assert_eq!(
        s.after_pass(t + 25 * US, t + 27 * US, false),
        NextPoll::Short(SHORT_POLL_US)
    );
    t += 27 * US;
    assert_eq!(s.after_pass(t + 25 * US, t + 90 * US, true), NextPoll::Now);
    assert_eq!(s.found_after_short, 1);
    assert_eq!(s.short_wait_ns, 25 * US);
    assert_eq!(s.max_wait_ns, 2 * MS - US);
    t += 90 * US;
    // idle again: short re-polls until the window closes, then jiffies
    let mut shorts = 0;
    loop {
        let start = t;
        t += 25 * US;
        match s.after_pass(start, t, false) {
            NextPoll::Short(_) => shorts += 1,
            NextPoll::Jiffy => break,
            NextPoll::Now => panic!("an empty pass never runs again at once"),
        }
    }
    assert!(shorts > 0 && shorts <= MAX_SHORT_STREAK);
    assert!(t - (s.last_active_ns.unwrap()) >= ACTIVE_WINDOW_NS);
    assert_eq!(s.after_pass(t + MS, t + MS + US, false), NextPoll::Jiffy);
    assert_eq!(s.empty_passes, s.short_polls + s.jiffy_sleeps);
    assert_eq!(s.short_polls, 2 + shorts as u64);
    assert_eq!(s.jiffy_sleeps, 3);
}

/// A clock that stands still never keeps the poller in short re-polls for more than `MAX_SHORT_STREAK` of them.
#[test]
fn short_streak_is_bounded() {
    let mut s = PollStats::EMPTY;
    let t = 7 * MS;
    assert_eq!(s.after_pass(t, t, true), NextPoll::Now);
    for _ in 0..MAX_SHORT_STREAK {
        assert_eq!(s.after_pass(t, t, false), NextPoll::Short(SHORT_POLL_US));
    }
    assert_eq!(s.after_pass(t, t, false), NextPoll::Jiffy);
    // the streak starts over after the jiffy
    assert_eq!(s.after_pass(t, t, false), NextPoll::Short(SHORT_POLL_US));
    assert_eq!(s.short_polls, u64::from(MAX_SHORT_STREAK) + 1);
    assert_eq!(s.jiffy_sleeps, 1);
}

#[test]
fn summary_packs_and_saturates() {
    let mut s = PollStats::EMPTY;
    s.empty_passes = 0x1_2345_6789;
    s.short_polls = 7;
    s.jiffy_sleeps = 0x1_0000_0000;
    s.found_after_short = 3;
    s.found_after_jiffy = 4;
    s.max_wait_ns = 1_950_400;
    s.short_wait_ns = 5_000_999;
    assert_eq!(
        s.summary(),
        [
            0x1_2345_6789,
            7 | 0xffff_ffff << 32,
            3 | 4 << 32,
            1950 | 5000 << 32
        ]
    );
    assert_eq!(PollStats::EMPTY.summary(), [0; 4]);
}
