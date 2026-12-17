/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

//! Streaming top-k selection for scored neighbors.

use std::{cmp::Ordering, num::NonZeroUsize};

use super::{Neighbor, ord};

#[derive(Debug, Clone)]
struct Entry<I> {
    neighbor: Neighbor<I>,
    arrival: u64,
}

impl<I> Entry<I> {
    fn compare(&self, other: &Self) -> Ordering {
        ord::fast_distance(&self.neighbor, &other.neighbor)
            .then_with(|| other.arrival.cmp(&self.arrival))
    }
}

/// Keeps the best `k` neighbors in a stream of distinct IDs. NaNs are ignored.
/// Equal distances (including signed zeros) favor later arrivals, even across batches.
///
/// Up to `2k` candidates accumulate between linear-time partitions. Each partition
/// retains the best `k` and updates the cutoff for subsequent insertions. Only the
/// final survivors need to be sorted.
///
/// # Example
///
/// ```rust
/// use std::num::NonZeroUsize;
/// use diskann::neighbor::{Neighbor, topk::Reservoir};
///
/// let mut best = Reservoir::new(NonZeroUsize::new(2).unwrap());
/// let mut batch = vec![Neighbor::new(8, 2.0), Neighbor::new(7, 1.0)];
/// best.batch_insert(&mut batch);
/// batch.push(Neighbor::new(3, 1.0));
/// best.batch_insert(&mut batch);
/// assert!(best.drain_sorted().map(Neighbor::as_tuple).eq([(3, 1.0), (7, 1.0)]));
/// ```
#[derive(Debug, Clone)]
pub struct Reservoir<I> {
    entries: Vec<Entry<I>>,
    k: NonZeroUsize,
    limit: usize,
    arrival: u64,
    threshold: f32,
}

impl<I> Reservoir<I> {
    /// Create an empty reservoir with a buffer that grows as candidates are accepted.
    pub fn new(k: NonZeroUsize) -> Self {
        let limit = k.get().saturating_mul(2);
        Self {
            entries: Vec::with_capacity(limit.min(256)),
            k,
            limit,
            arrival: 0,
            threshold: f32::INFINITY,
        }
    }

    /// Discard an unfinished query and keep the allocation for reuse.
    pub fn clear(&mut self) {
        self.entries.clear();
        self.arrival = 0;
        self.threshold = f32::INFINITY;
    }

    /// Consider a single scored neighbor.
    #[inline]
    pub fn insert(&mut self, neighbor: Neighbor<I>) {
        if *neighbor.distance() <= self.threshold {
            self.push(neighbor);
            if self.entries.len() == self.limit {
                self.shrink();
            }
        }
    }

    /// Consume the batch in arrival order. On return it is empty and retains its capacity.
    pub fn batch_insert(&mut self, batch: &mut Vec<Neighbor<I>>) {
        let mut pending = batch.drain(..);
        while pending.len() != 0 {
            // The cutoff stays valid until the next partition, even for a batch larger than 2k.
            let cutoff = self.threshold;
            let room = self.limit - self.entries.len();
            for neighbor in pending
                .by_ref()
                .filter(|n| *n.distance() <= cutoff)
                .take(room)
            {
                self.push(neighbor);
            }
            if self.entries.len() == self.limit {
                self.shrink();
            }
        }
    }

    /// Drain the results in ascending distance order. Dropping the iterator also
    /// discards any unread results. The next query reuses the buffer with a fresh cutoff.
    pub fn drain_sorted(&mut self) -> impl ExactSizeIterator<Item = Neighbor<I>> + '_ {
        if self.entries.len() > self.k.get() {
            self.shrink();
        }
        self.entries.sort_unstable_by(Entry::compare);
        self.arrival = 0;
        self.threshold = f32::INFINITY;
        self.entries.drain(..).map(|entry| entry.neighbor)
    }

    #[inline]
    fn push(&mut self, neighbor: Neighbor<I>) {
        let len = self.entries.len();
        if len == self.entries.capacity() {
            self.grow(len);
        }
        self.entries.push(Entry {
            neighbor,
            arrival: self.arrival,
        });
        self.arrival += 1;
    }

    #[cold]
    fn grow(&mut self, len: usize) {
        self.entries.reserve_exact(len.max(1).min(self.limit - len));
    }

    fn shrink(&mut self) {
        let (_, pivot, _) = self
            .entries
            .select_nth_unstable_by(self.k.get() - 1, Entry::compare);
        self.threshold = *pivot.neighbor.distance();
        self.entries.truncate(self.k.get());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bits(n: Neighbor<u128>) -> (u128, u32) {
        (*n.id(), n.distance().to_bits())
    }

    fn check_batches(distances: &[f32], k: usize) {
        let candidates: Vec<_> = distances
            .iter()
            .enumerate()
            .map(|(i, &d)| Neighbor::new((distances.len() - i) as u128, d))
            .collect();
        // Stable distance sorting of reversed input gives later arrivals precedence.
        let mut reference: Vec<_> = candidates
            .iter()
            .rev()
            .copied()
            .filter(|n| !n.distance().is_nan())
            .collect();
        reference.sort_by(|a, b| a.distance().partial_cmp(b.distance()).unwrap());
        reference.truncate(k);
        let expected: Vec<_> = reference.into_iter().map(bits).collect();
        let mut reservoir = Reservoir::new(NonZeroUsize::new(k).unwrap());
        for &n in &candidates {
            reservoir.insert(n);
        }
        assert!(
            reservoir
                .drain_sorted()
                .map(bits)
                .eq(expected.iter().copied())
        );
        for batch_size in [1, 7, k, 2 * k, 2 * k + 1, 4096] {
            let mut batch = Vec::with_capacity(batch_size);
            reservoir.batch_insert(&mut batch);
            for chunk in candidates.chunks(batch_size) {
                batch.extend_from_slice(chunk);
                reservoir.batch_insert(&mut batch);
                assert!(batch.is_empty());
                assert!(batch.capacity() >= batch_size);
                assert!(reservoir.entries.len() < reservoir.limit);
            }
            assert!(
                reservoir
                    .drain_sorted()
                    .map(bits)
                    .eq(expected.iter().copied()),
                "k={k}, batch={batch_size}"
            );
        }
    }

    #[test]
    fn matches_stable_reference_across_batch_boundaries() {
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
    fn interleaved_scalar_and_batch_share_one_arrival_order() {
        let mut reservoir = Reservoir::new(NonZeroUsize::new(2).unwrap());
        let mut batch = vec![Neighbor::new(9, -0.0), Neighbor::new(8, 0.0)];
        reservoir.batch_insert(&mut batch);
        reservoir.insert(Neighbor::new(7, -0.0));
        batch.extend([Neighbor::new(6, 0.0), Neighbor::new(5, f32::NAN)]);
        reservoir.batch_insert(&mut batch);
        reservoir.insert(Neighbor::new(4, f32::INFINITY));
        assert!(
            reservoir
                .drain_sorted()
                .map(bits)
                .eq([(6, 0.0f32.to_bits()), (7, (-0.0f32).to_bits())])
        );
    }

    #[test]
    fn bounded_growth_and_short_scans() {
        for (k, count, max_capacity) in [(usize::MAX, 300, 600), (1001, 10000, 2002)] {
            let mut reservoir = Reservoir::new(NonZeroUsize::new(k).unwrap());
            let mut batch = (0..count)
                .map(|id| Neighbor::new(id, -(id as f32)))
                .collect();
            reservoir.batch_insert(&mut batch);
            assert!(reservoir.entries.capacity() <= max_capacity);
            assert_eq!(reservoir.drain_sorted().len(), k.min(count));
        }
    }

    #[test]
    fn partial_drain_and_clear_reset_for_next_query() {
        let mut reservoir = Reservoir::new(NonZeroUsize::new(300).unwrap());
        let mut batch: Vec<_> = (0..1200)
            .map(|id| Neighbor::new(id.to_string(), 0.0))
            .collect();
        let capacity = batch.capacity();
        reservoir.batch_insert(&mut batch);
        let retained_capacity = reservoir.entries.capacity();
        assert_eq!(reservoir.drain_sorted().next().unwrap().id(), "1199");
        assert_eq!(reservoir.drain_sorted().count(), 0);
        reservoir.insert(Neighbor::new(String::from("next"), f32::INFINITY));
        assert_eq!(reservoir.drain_sorted().next().unwrap().id(), "next");
        batch.extend((0..700).map(|id| Neighbor::new(id.to_string(), -1.0)));
        reservoir.batch_insert(&mut batch);
        reservoir.clear();
        reservoir.insert(Neighbor::new(String::from("after clear"), f32::INFINITY));
        assert_eq!(reservoir.drain_sorted().next().unwrap().id(), "after clear");
        assert_eq!(reservoir.entries.capacity(), retained_capacity);
        assert_eq!(batch.capacity(), capacity);
    }
}
