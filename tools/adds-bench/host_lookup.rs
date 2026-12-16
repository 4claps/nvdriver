// SPDX-License-Identifier: MIT
//! Host-only lookup-cost experiment. Not an implementation of RM delivery.
use std::{collections::BTreeMap, hint::black_box, time::Instant};

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
struct Key(u32, u64, u32);
#[derive(Clone, Copy)]
struct Waiter {
    key: Key,
    threshold: u64,
}
type Slots = Vec<Option<Waiter>>;

fn scan(slots: &Slots, surfaces: &[u32], key: Key, value: u64, out: &mut Vec<usize>) {
    out.clear();
    for (i, slot) in slots.iter().enumerate() {
        if let Some(w) = slot {
            if w.key.2 == key.2
                && surfaces.iter().any(|s| *s == w.key.0)
                && w.key == key
                && value >= w.threshold
            {
                out.push(i);
            }
        }
    }
}
fn surface_scan(
    slots: &Slots,
    surfaces: &BTreeMap<u32, ()>,
    key: Key,
    value: u64,
    out: &mut Vec<usize>,
) {
    out.clear();
    for (i, slot) in slots.iter().enumerate() {
        if let Some(w) = slot {
            if w.key.2 == key.2
                && surfaces.contains_key(&w.key.0)
                && w.key == key
                && value >= w.threshold
            {
                out.push(i);
            }
        }
    }
}
#[derive(Default)]
struct Index(BTreeMap<Key, Vec<usize>>);
impl Index {
    fn insert(&mut self, key: Key, slot: usize) {
        let slots = self.0.entry(key).or_default();
        match slots.binary_search(&slot) {
            Ok(_) => panic!("duplicate slot"),
            Err(i) => slots.insert(i, slot),
        }
    }
    fn remove(&mut self, key: Key, slot: usize) {
        let slots = self.0.get_mut(&key).expect("key missing");
        slots.remove(slots.binary_search(&slot).expect("slot missing"));
        if slots.is_empty() {
            self.0.remove(&key);
        }
    }
    fn from_slots(slots: &Slots) -> Self {
        let mut index = Self::default();
        for (i, s) in slots.iter().enumerate() {
            if let Some(w) = s {
                index.insert(w.key, i);
            }
        }
        index
    }
    fn candidates(
        &self,
        slots: &Slots,
        surfaces: &BTreeMap<u32, ()>,
        key: Key,
        value: u64,
        out: &mut Vec<usize>,
    ) {
        out.clear();
        if !surfaces.contains_key(&key.0) {
            return;
        }
        if let Some(ids) = self.0.get(&key) {
            for &i in ids {
                let w = slots[i].expect("stale index");
                assert_eq!(w.key, key, "stale key");
                if value >= w.threshold {
                    out.push(i);
                }
            }
        }
    }
}
fn fixture(n: usize, density: usize, surface_count: usize) -> (Slots, Vec<u32>, Key) {
    let key = Key(1, 0, 0);
    let surfaces = (1..=surface_count as u32).collect();
    let slots = (0..n)
        .map(|i| {
            Some(Waiter {
                key: if i < density {
                    key
                } else {
                    Key(
                        (i % surface_count) as u32 + 1,
                        1 + (i / surface_count) as u64,
                        0,
                    )
                },
                threshold: (i % 3) as u64,
            })
        })
        .collect();
    (slots, surfaces, key)
}
fn timed(mut f: impl FnMut(), count: usize) -> u128 {
    let t = Instant::now();
    for _ in 0..count {
        f();
    }
    t.elapsed().as_nanos()
}
fn main() {
    println!(
        "waiters,surfaces,density,rep,operations,scan_ns,surface_index_ns,target_index_ns,churn_ns,build_ns"
    );
    for n in [1usize, 8, 64, 512] {
        for surface_count in [1, n]
            .into_iter()
            .collect::<std::collections::BTreeSet<_>>()
        {
            for density in [0, 1, n]
                .into_iter()
                .collect::<std::collections::BTreeSet<_>>()
            {
                let (slots, surfaces, key) = fixture(n, density, surface_count);
                let surface_map = surfaces.iter().map(|&s| (s, ())).collect();
                let mut index = Index::from_slots(&slots);
                let mut a = Vec::with_capacity(n);
                let mut b = Vec::with_capacity(n);
                let mut c = Vec::with_capacity(n);
                for value in [0, 2, 1, 0] {
                    scan(&slots, &surfaces, key, value, &mut a);
                    surface_scan(&slots, &surface_map, key, value, &mut b);
                    index.candidates(&slots, &surface_map, key, value, &mut c);
                    assert_eq!(a, b);
                    assert_eq!(a, c);
                }
                let count = (100_000 / n).max(100);
                for rep in 0..9 {
                    let mut elapsed = [0; 3];
                    for mode in [rep % 3, (rep + 1) % 3, (rep + 2) % 3] {
                        elapsed[mode] = match mode {
                            0 => timed(
                                || {
                                    scan(
                                        black_box(&slots),
                                        black_box(&surfaces),
                                        black_box(key),
                                        black_box(2),
                                        &mut a,
                                    );
                                    black_box(&a);
                                },
                                count,
                            ),
                            1 => timed(
                                || {
                                    surface_scan(
                                        black_box(&slots),
                                        black_box(&surface_map),
                                        black_box(key),
                                        black_box(2),
                                        &mut b,
                                    );
                                    black_box(&b);
                                },
                                count,
                            ),
                            _ => timed(
                                || {
                                    index.candidates(
                                        black_box(&slots),
                                        black_box(&surface_map),
                                        black_box(key),
                                        black_box(2),
                                        &mut c,
                                    );
                                    black_box(&c);
                                },
                                count,
                            ),
                        };
                    }
                    let w = slots[n - 1].unwrap();
                    let churn = timed(
                        || {
                            index.remove(w.key, n - 1);
                            index.insert(w.key, n - 1);
                            black_box(&index);
                        },
                        count,
                    );
                    let build = timed(
                        || {
                            black_box(Index::from_slots(black_box(&slots)));
                        },
                        1,
                    );
                    println!(
                        "{n},{surface_count},{density},{rep},{count},{},{},{},{churn},{build}",
                        elapsed[0], elapsed[1], elapsed[2]
                    );
                }
            }
        }
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn sparse_dense_and_nonmonotonic_values() {
        for n in [1, 8, 64, 512] {
            for density in [0, 1, n] {
                let (slots, surfaces, key) = fixture(n, density, n);
                let map = surfaces.iter().map(|&s| (s, ())).collect();
                let index = Index::from_slots(&slots);
                let (mut a, mut b, mut c) = (vec![], vec![], vec![]);
                for v in [0, 2, 1, 0, 2] {
                    scan(&slots, &surfaces, key, v, &mut a);
                    surface_scan(&slots, &map, key, v, &mut b);
                    index.candidates(&slots, &map, key, v, &mut c);
                    assert_eq!(a, b);
                    assert_eq!(a, c);
                }
            }
        }
    }
    #[test]
    fn cancellation_reuse_teardown_and_order() {
        let (mut slots, surfaces, key) = fixture(8, 8, 8);
        let mut map: BTreeMap<_, _> = surfaces.iter().map(|&s| (s, ())).collect();
        let mut index = Index::from_slots(&slots);
        index.remove(key, 2);
        slots[2] = None;
        let other = Key(2, 1, 0);
        slots[2] = Some(Waiter {
            key: other,
            threshold: 0,
        });
        index.insert(other, 2);
        let (mut a, mut b) = (vec![], vec![]);
        scan(&slots, &surfaces, key, 2, &mut a);
        index.candidates(&slots, &map, key, 2, &mut b);
        assert_eq!(a, b);
        assert!(!b.contains(&2));
        map.remove(&key.0);
        index.candidates(&slots, &map, key, 2, &mut b);
        assert!(b.is_empty());
    }
    #[test]
    fn no_implicit_readiness_or_other_gpu_match() {
        let (slots, surfaces, key) = fixture(8, 8, 8);
        let map = surfaces.iter().map(|&s| (s, ())).collect();
        let index = Index::from_slots(&slots);
        let mut out = vec![];
        index.candidates(&slots, &map, Key(key.0, key.1, 1), 2, &mut out);
        assert!(out.is_empty());
        index.candidates(&slots, &map, key, 0, &mut out);
        assert_eq!(out, vec![0, 3, 6]);
    }
}
