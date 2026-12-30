/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

//! Streaming top-k selection for scored neighbors.

use std::{num::NonZeroUsize, vec::Drain};

use super::{Neighbor, ord};

/// Keeps the best `k` neighbors in a stream of distinct IDs. NaNs are ignored.
/// Equal distances (including signed zeros) may appear in any order. When a tie
/// crosses the top-k boundary, any of the tied neighbors may be retained.
///
/// Up to `2k` candidates accumulate between linear-time partitions. Once a
/// partition retains the best `k`, only candidates strictly closer than its
/// cutoff can improve the result. The final survivors are sorted when drained.
///
/// # Example
///
/// ```rust
/// use std::num::NonZeroUsize;
/// use diskann::neighbor::{Neighbor, topk::Reservoir};
///
/// let mut best = Reservoir::new(NonZeroUsize::new(2).unwrap());
/// let mut batch = vec![Neighbor::new(8, 3.0), Neighbor::new(7, 1.0)];
/// best.batch_insert(batch.drain(..));
/// best.insert(Neighbor::new(3, 2.0));
/// assert!(best.drain_sorted().map(Neighbor::as_tuple).eq([(7, 1.0), (3, 2.0)]));
/// ```
#[derive(Debug, Clone)]
pub struct Reservoir<I> {
    entries: Vec<Neighbor<I>>,
    k: NonZeroUsize,
    limit: usize,
    threshold: Option<f32>,
}

impl<I> Reservoir<I> {
    /// Create an empty reservoir with a buffer that grows as candidates are accepted.
    pub fn new(k: NonZeroUsize) -> Self {
        let limit = k.get().saturating_mul(2);
        Self {
            entries: Vec::with_capacity(limit.min(256)),
            k,
            limit,
            threshold: None,
        }
    }

    /// Discard an unfinished query and keep the allocation for reuse.
    pub fn clear(&mut self) {
        self.entries.clear();
        self.threshold = None;
    }

    /// Consider a single scored neighbor.
    #[inline]
    pub fn insert(&mut self, neighbor: Neighbor<I>) {
        if accepts(*neighbor.distance(), self.threshold) {
            if self.entries.len() == self.entries.capacity() {
                self.grow();
            }
            self.entries.push(neighbor);
            if self.entries.len() == self.limit {
                self.shrink();
            }
        }
    }

    /// Consume scored neighbors. A caller can pass `batch.drain(..)` to reuse a vector.
    pub fn batch_insert(&mut self, batch: impl IntoIterator<Item = Neighbor<I>>) {
        let mut pending = batch.into_iter();
        loop {
            let cutoff = self.threshold;
            let mut accepted = pending.by_ref().filter(|n| accepts(*n.distance(), cutoff));
            let Some(first) = accepted.next() else { break };
            if self.entries.len() == self.entries.capacity() {
                self.grow();
            }
            // Fill the allocated segment under one cutoff. Grow only when another
            // accepted neighbor exists, even if the input has an enormous size hint.
            let end = self.entries.capacity().min(self.limit);
            self.entries.push(first);
            self.entries.extend(accepted.take(end - self.entries.len()));
            if self.entries.len() == self.limit {
                self.shrink();
            } else if self.entries.len() < end {
                break;
            }
        }
    }

    /// Drain the results in ascending distance order. Dropping the iterator also
    /// discards any unread results. The next query reuses the buffer with a fresh cutoff.
    pub fn drain_sorted(&mut self) -> Drain<'_, Neighbor<I>> {
        if self.entries.len() > self.k.get() {
            self.shrink();
        }
        self.entries.sort_unstable_by(ord::fast_distance);
        self.threshold = None;
        self.entries.drain(..)
    }

    #[cold]
    fn grow(&mut self) {
        let len = self.entries.len();
        self.entries.reserve_exact(len.max(1).min(self.limit - len));
    }

    fn shrink(&mut self) {
        let (_, pivot, _) = self
            .entries
            .select_nth_unstable_by(self.k.get() - 1, ord::fast_distance);
        self.threshold = Some(*pivot.distance());
        self.entries.truncate(self.k.get());
    }
}

#[inline]
fn accepts(distance: f32, threshold: Option<f32>) -> bool {
    match threshold {
        Some(cutoff) => distance < cutoff,
        None => !distance.is_nan(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn check_batches(distances: &[f32], k: usize) {
        let candidates: Vec<_> = distances
            .iter()
            .enumerate()
            .map(|(i, &d)| Neighbor::new(i as u128, d))
            .collect();
        let mut expected: Vec<_> = distances.iter().copied().filter(|d| !d.is_nan()).collect();
        expected.sort_by(|a, b| a.partial_cmp(b).unwrap());
        expected.truncate(k);
        let check = |results: Drain<'_, Neighbor<u128>>| {
            assert_eq!(results.len(), expected.len());
            let mut seen = vec![false; candidates.len()];
            for (n, &distance) in results.zip(&expected) {
                assert_eq!(*n.distance(), distance);
                let id = usize::try_from(*n.id()).unwrap();
                assert!(!seen[id]);
                seen[id] = true;
                assert_eq!(n.distance().to_bits(), distances[id].to_bits());
            }
        };
        let mut reservoir = Reservoir::new(NonZeroUsize::new(k).unwrap());
        for &n in &candidates {
            reservoir.insert(n);
        }
        check(reservoir.drain_sorted());
        for batch_size in [1, 7, k, 2 * k, 2 * k + 1, 4096] {
            reservoir.batch_insert([]);
            for chunk in candidates.chunks(batch_size) {
                reservoir.batch_insert(chunk.iter().copied());
                assert!(reservoir.entries.len() < reservoir.limit);
            }
            check(reservoir.drain_sorted());
        }
    }

    #[test]
    fn matches_sorted_distances_across_batch_boundaries() {
        use rand::{Rng, SeedableRng, rngs::StdRng};
        let mut rng = StdRng::seed_from_u64(1638);
        let random: Vec<f32> = (0..4097).map(|_| rng.random_range(-1.0..1.0)).collect();
        let ties: Vec<_> = random.iter().map(|d| (d * 8.0).floor()).collect();
        let mut ascending = random.clone();
        ascending.sort_by(f32::total_cmp);
        let descending: Vec<_> = ascending.iter().rev().copied().collect();
        for k in [1, 10, 1000, 5000] {
            for scores in [&random, &ties, &ascending, &descending] {
                check_batches(scores, k);
            }
        }
    }

    #[test]
    fn empty_nan_zero_and_infinity() {
        let scores = [f32::NAN, f32::INFINITY, -0.0, 0.0, f32::NEG_INFINITY, -0.0].repeat(31);
        for k in [1, 35, 100, 200] {
            for seq in [&[][..], &[f32::NAN; 17], &[f32::INFINITY; 73], &scores] {
                check_batches(seq, k);
            }
        }
    }

    #[test]
    fn equal_cutoff_is_rejected_after_partition() {
        let mut reservoir = Reservoir::new(NonZeroUsize::new(2).unwrap());
        reservoir.batch_insert((0..4).map(|i| Neighbor::new(i, f32::INFINITY)));
        let retained: Vec<_> = reservoir.entries.iter().map(|n| *n.id()).collect();
        reservoir.insert(Neighbor::new(4, f32::INFINITY));
        reservoir.batch_insert((5..10_000).map(|i| Neighbor::new(i, f32::INFINITY)));
        assert!(reservoir.entries.iter().map(|n| *n.id()).eq(retained));
        reservoir.insert(Neighbor::new(10_000, -0.0));
        reservoir.batch_insert([Neighbor::new(10_001, 1.0)]);
        assert!(
            reservoir
                .drain_sorted()
                .map(Neighbor::as_tuple)
                .eq([(10_000, -0.0), (10_001, 1.0)])
        );
    }

    #[test]
    fn bounded_growth_and_short_scans() {
        for (k, count, max_capacity) in [(usize::MAX, 300, 600), (1001, 10000, 2002)] {
            let mut reservoir = Reservoir::new(NonZeroUsize::new(k).unwrap());
            reservoir.batch_insert((0..count).map(|id| Neighbor::new(id, -(id as f32))));
            assert!(reservoir.entries.capacity() <= max_capacity);
            assert_eq!(reservoir.drain_sorted().len(), k.min(count));
        }
    }

    #[test]
    fn partial_drain_and_clear_reset_for_next_query() {
        let mut reservoir = Reservoir::new(NonZeroUsize::new(300).unwrap());
        let mut batch: Vec<_> = (0..1200)
            .map(|id| Neighbor::new(id.to_string(), id as f32))
            .collect();
        let capacity = batch.capacity();
        reservoir.batch_insert(batch.drain(..));
        let retained_capacity = reservoir.entries.capacity();
        assert_eq!(reservoir.drain_sorted().next().unwrap().id(), "0");
        assert_eq!(reservoir.drain_sorted().count(), 0);
        reservoir.insert(Neighbor::new(String::from("next"), f32::INFINITY));
        assert_eq!(reservoir.drain_sorted().next().unwrap().id(), "next");
        batch.extend((0..700).map(|id| Neighbor::new(id.to_string(), -1.0)));
        reservoir.batch_insert(batch.drain(..));
        reservoir.clear();
        reservoir.insert(Neighbor::new(String::from("after clear"), f32::INFINITY));
        assert_eq!(reservoir.drain_sorted().next().unwrap().id(), "after clear");
        assert_eq!(reservoir.entries.capacity(), retained_capacity);
        assert_eq!(batch.capacity(), capacity);
    }
}
